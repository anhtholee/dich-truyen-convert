from __future__ import annotations

import base64
import html
import io
import posixpath
import re
import uuid
import zipfile
from typing import Any, Optional
from urllib.parse import unquote

import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Emu
from lxml import etree as lxml_etree

from app.security import parse_xml_safely

VALID_PDF_FIT_MODES = {"match_image", "fit_page", "fill_page"}
_PREVIEW_MAX_WIDTH = 360
_COVER_MIME_MAP = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
}
_EXT_BY_FORMAT = {
    "png": "png",
    "jpeg": "jpg",
    "jpg": "jpg",
}


def _to_rgb_pixmap(pm: pymupdf.Pixmap) -> pymupdf.Pixmap:
    if pm.colorspace is None or pm.colorspace.n != 3 or pm.alpha:
        return pymupdf.Pixmap(pymupdf.csRGB, pm)
    return pm


def _make_preview_data_url(image_bytes: bytes, *, max_width: int = _PREVIEW_MAX_WIDTH) -> Optional[str]:
    try:
        pm = pymupdf.Pixmap(image_bytes)
        return _pixmap_to_preview_data_url(pm, max_width=max_width)
    except Exception:
        return None


def _pixmap_to_preview_data_url(pm: pymupdf.Pixmap, *, max_width: int = _PREVIEW_MAX_WIDTH) -> Optional[str]:
    try:
        rgb = _to_rgb_pixmap(pm)
        if rgb.width > max_width and rgb.height > 0:
            scale = max_width / float(rgb.width)
            target_w = max(1, int(round(rgb.width * scale)))
            target_h = max(1, int(round(rgb.height * scale)))
            rgb = pymupdf.Pixmap(rgb, target_w, target_h)
        jpeg_bytes = rgb.tobytes("jpeg", jpg_quality=80)
        encoded = base64.b64encode(jpeg_bytes).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None


def _normalize_cover_image(image_bytes: bytes, canonical_fmt: str) -> tuple[bytes, str, int, int]:
    """Keep PNG/JPEG untouched; convert WEBP to PNG for universal PDF/EPUB/DOCX compatibility."""
    if canonical_fmt == "webp":
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(image_bytes)) as img:
            out_buf = io.BytesIO()
            img.save(out_buf, format="PNG")
            return out_buf.getvalue(), "png", int(img.width), int(img.height)
    pm = pymupdf.Pixmap(image_bytes)
    width = int(pm.width)
    height = int(pm.height)
    if canonical_fmt in {"png", "jpeg"}:
        return image_bytes, _EXT_BY_FORMAT[canonical_fmt], width, height
    if pm.colorspace is None or pm.colorspace.n not in (1, 3):
        pm = pymupdf.Pixmap(pymupdf.csRGB, pm)
    return pm.tobytes("png"), "png", width, height


def _center_crop_image_for_aspect(image_bytes: bytes, target_aspect: float) -> bytes:
    """Center-crop a raster image to match target_aspect without distortion."""
    pm = _to_rgb_pixmap(pymupdf.Pixmap(image_bytes))
    img_w = pm.width
    img_h = pm.height
    if img_w <= 0 or img_h <= 0 or target_aspect <= 0:
        return image_bytes

    src_aspect = img_w / float(img_h)
    if abs(src_aspect - target_aspect) < 0.005:
        return image_bytes

    if src_aspect > target_aspect:
        new_w = max(1, int(round(img_h * target_aspect)))
        x0 = max(0, (img_w - new_w) // 2)
        crop_rect = pymupdf.IRect(x0, 0, x0 + new_w, img_h)
    else:
        new_h = max(1, int(round(img_w / target_aspect)))
        y0 = max(0, (img_h - new_h) // 2)
        crop_rect = pymupdf.IRect(0, y0, img_w, y0 + new_h)

    cropped = pymupdf.Pixmap(pm.colorspace, crop_rect, 0)
    cropped.copy(pm, crop_rect)
    return cropped.tobytes("png")


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _zip_find_name(zf: zipfile.ZipFile, target_path: str) -> Optional[str]:
    norm_target = posixpath.normpath(unquote(target_path).replace("\\", "/")).lstrip("./")
    names = zf.namelist()
    for name in names:
        if name == norm_target or name.lstrip("./") == norm_target:
            return name
    lower_target = norm_target.lower()
    for name in names:
        if name.replace("\\", "/").lstrip("./").lower() == lower_target:
            return name
    return None


def _parse_epub_package(zf: zipfile.ZipFile) -> tuple[str, Any]:
    container_name = _zip_find_name(zf, "META-INF/container.xml")
    if not container_name:
        raise ValueError("File EPUB thiếu META-INF/container.xml.")
    container_root = parse_xml_safely(zf.read(container_name))
    opf_path = ""
    for el in container_root.iter():
        if _local_name(el.tag) == "rootfile":
            full_path = (el.get("full-path") or "").strip()
            if full_path:
                opf_path = full_path
                break
    if not opf_path:
        raise ValueError("Không tìm thấy đường dẫn OPF trong container.xml.")
    opf_zip_name = _zip_find_name(zf, opf_path)
    if not opf_zip_name:
        raise ValueError(f"Không tìm thấy file OPF '{opf_path}' trong EPUB.")
    opf_root = parse_xml_safely(zf.read(opf_zip_name))
    return opf_zip_name, opf_root


def _resolve_epub_existing_cover(
    zf: zipfile.ZipFile,
    opf_zip_name: str,
    opf_root: Any,
) -> tuple[bool, Optional[bytes], str]:
    opf_dir = posixpath.dirname(opf_zip_name.replace("\\", "/"))
    manifest_items: dict[str, dict[str, str]] = {}
    for el in opf_root.iter():
        if _local_name(el.tag) == "item":
            item_id = (el.get("id") or "").strip()
            if item_id:
                manifest_items[item_id] = {
                    "href": (el.get("href") or "").strip(),
                    "media_type": (el.get("media-type") or "").strip().lower(),
                    "properties": (el.get("properties") or "").strip(),
                }

    cover_id = ""
    # 1. EPUB 3 cover-image property
    for item_id, meta in manifest_items.items():
        props = set(meta["properties"].split())
        if "cover-image" in props and meta["media_type"].startswith("image/"):
            cover_id = item_id
            break

    # 2. EPUB 2 <meta name="cover" content="..."/>
    if not cover_id:
        for el in opf_root.iter():
            if _local_name(el.tag) == "meta" and (el.get("name") or "").strip().lower() == "cover":
                candidate = (el.get("content") or "").strip()
                if candidate in manifest_items:
                    cover_id = candidate
                    break

    if cover_id:
        href = manifest_items[cover_id]["href"]
        full_href = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
        entry = _zip_find_name(zf, full_href)
        if entry:
            try:
                return True, zf.read(entry), manifest_items[cover_id]["href"]
            except Exception:
                return True, None, manifest_items[cover_id]["href"]
        return True, None, href

    # 3. Fallback: check first spine item XHTML for an embedded image
    spine_first_id = ""
    for el in opf_root.iter():
        if _local_name(el.tag) == "itemref":
            spine_first_id = (el.get("idref") or "").strip()
            if spine_first_id:
                break
    if spine_first_id and spine_first_id in manifest_items:
        xhtml_href = manifest_items[spine_first_id]["href"]
        xhtml_full = posixpath.normpath(posixpath.join(opf_dir, xhtml_href)) if opf_dir else xhtml_href
        xhtml_entry = _zip_find_name(zf, xhtml_full)
        if xhtml_entry:
            try:
                xhtml_bytes = zf.read(xhtml_entry)
                m = re.search(
                    rb'(?:src|href)\s*=\s*["\']([^"\']+\.(?:png|jpe?g|webp|gif))["\']',
                    xhtml_bytes,
                    re.IGNORECASE,
                )
                if m:
                    img_rel = m.group(1).decode("utf-8", errors="ignore")
                    xhtml_dir = posixpath.dirname(xhtml_entry.replace("\\", "/"))
                    img_full = posixpath.normpath(posixpath.join(xhtml_dir, img_rel)) if xhtml_dir else img_rel
                    img_entry = _zip_find_name(zf, img_full)
                    if img_entry:
                        return True, zf.read(img_entry), img_rel
            except Exception:
                pass
    return False, None, ""


def _inspect_pdf_cover(book_bytes: bytes, filename: str) -> dict[str, Any]:
    with pymupdf.open(stream=book_bytes, filetype="pdf") as doc:
        page_count = doc.page_count
        title = (doc.metadata or {}).get("title") or filename
        if page_count == 0:
            raise ValueError("File PDF không có trang nào.")
        page0 = doc[0]
        rect = page0.rect
        has_images = len(page0.get_images(full=False)) > 0
        scale = min(1.0, _PREVIEW_MAX_WIDTH / max(1.0, float(rect.width)))
        pm = page0.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        preview_url = _pixmap_to_preview_data_url(pm)
        return {
            "filename": filename,
            "format": "pdf",
            "title": title,
            "page_count": page_count,
            "page_width_pt": round(float(rect.width), 1),
            "page_height_pt": round(float(rect.height), 1),
            "has_existing_cover": has_images,
            "existing_preview_data_url": preview_url,
            "preview_label": "Trang 1 hiện tại" + (" (có ảnh bìa)" if has_images else ""),
        }


def _inspect_epub_cover(book_bytes: bytes, filename: str) -> dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(book_bytes), "r") as zf:
        opf_zip_name, opf_root = _parse_epub_package(zf)
        title = filename
        for el in opf_root.iter():
            if _local_name(el.tag) == "title" and (el.text or "").strip():
                title = el.text.strip()
                break
        spine_count = sum(1 for el in opf_root.iter() if _local_name(el.tag) == "itemref")
        has_cover, cover_bytes, _href = _resolve_epub_existing_cover(zf, opf_zip_name, opf_root)
        preview_url = _make_preview_data_url(cover_bytes) if cover_bytes else None
        return {
            "filename": filename,
            "format": "epub",
            "title": title,
            "page_count": spine_count,
            "has_existing_cover": has_cover,
            "existing_preview_data_url": preview_url,
            "preview_label": "Bìa EPUB hiện tại" if has_cover else "Chưa phát hiện ảnh bìa",
        }


def _inspect_docx_cover(book_bytes: bytes, filename: str) -> dict[str, Any]:
    doc = Document(io.BytesIO(book_bytes))
    title = (doc.core_properties.title or "").strip() or filename
    para_count = len(doc.paragraphs)
    has_cover = False
    preview_url: Optional[str] = None

    # Check the top paragraphs for an embedded image before substantial body text
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    for p in doc.paragraphs[:5]:
        xml = p._element
        for el in xml.iter():
            tag = _local_name(el.tag)
            rid = ""
            if tag == "blip":
                rid = el.get(f"{{{r_ns}}}embed") or el.get(f"{{{r_ns}}}link") or ""
            elif tag == "imagedata":
                rid = el.get(f"{{{r_ns}}}id") or ""
            if rid and rid in doc.part.related_parts:
                part = doc.part.related_parts[rid]
                ctype = (getattr(part, "content_type", "") or "").lower()
                if ctype.startswith("image/"):
                    has_cover = True
                    preview_url = _make_preview_data_url(part.blob)
                    break
        if has_cover:
            break
        if len((p.text or "").strip()) > 200:
            break

    return {
        "filename": filename,
        "format": "docx",
        "title": title,
        "page_count": para_count,
        "has_existing_cover": has_cover,
        "existing_preview_data_url": preview_url,
        "preview_label": "Ảnh ở đầu file DOCX hiện tại" if has_cover else "Chưa phát hiện ảnh bìa",
    }


def inspect_book_cover(book_bytes: bytes, ext: str, filename: str) -> dict[str, Any]:
    """Inspect a PDF, EPUB, or DOCX book and return cover preview metadata."""
    ext_lc = (ext or "").strip().lower()
    if ext_lc == ".pdf":
        return _inspect_pdf_cover(book_bytes, filename)
    if ext_lc == ".epub":
        return _inspect_epub_cover(book_bytes, filename)
    if ext_lc == ".docx":
        return _inspect_docx_cover(book_bytes, filename)
    raise ValueError(f"Định dạng '{ext_lc}' chưa được hỗ trợ để thêm bìa.")


def _add_cover_to_pdf(
    book_bytes: bytes,
    norm_image_bytes: bytes,
    img_w: int,
    img_h: int,
    *,
    pdf_fit: str = "match_image",
) -> bytes:
    fit_mode = (pdf_fit or "match_image").strip().lower()
    if fit_mode not in VALID_PDF_FIT_MODES:
        raise ValueError(f"Chế độ căn chỉnh PDF '{fit_mode}' không hợp lệ.")

    with pymupdf.open(stream=book_bytes, filetype="pdf") as doc:
        if doc.page_count == 0:
            raise ValueError("File PDF không có trang nào.")
        ref_rect = doc[0].rect
        ref_w = float(ref_rect.width) if ref_rect.width > 10 else 595.0
        ref_h = float(ref_rect.height) if ref_rect.height > 10 else 842.0

        img_aspect = max(0.05, min(20.0, img_w / float(max(1, img_h))))
        if fit_mode == "match_image":
            page_h = ref_h
            page_w = max(72.0, min(ref_h * 4.0, ref_h * img_aspect))
            insert_stream = norm_image_bytes
            keep_prop = False
        elif fit_mode == "fill_page":
            page_w, page_h = ref_w, ref_h
            insert_stream = _center_crop_image_for_aspect(norm_image_bytes, page_w / page_h)
            keep_prop = False
        else:  # fit_page
            page_w, page_h = ref_w, ref_h
            insert_stream = norm_image_bytes
            keep_prop = True

        toc = doc.get_toc(simple=False)
        cover_page = doc.new_page(pno=0, width=page_w, height=page_h)
        cover_page.insert_image(
            pymupdf.Rect(0, 0, page_w, page_h),
            stream=insert_stream,
            keep_proportion=keep_prop,
        )

        if toc:
            shifted_toc = []
            for entry in toc:
                item = list(entry)
                if len(item) >= 3 and isinstance(item[2], int) and item[2] >= 1:
                    item[2] += 1
                if len(item) >= 4 and isinstance(item[3], dict):
                    dest = dict(item[3])
                    if isinstance(dest.get("page"), int) and dest["page"] >= 0:
                        dest["page"] += 1
                    item[3] = dest
                shifted_toc.append(item)
            try:
                doc.set_toc(shifted_toc)
            except Exception:
                pass

        return doc.tobytes(garbage=1, deflate=True)


def _add_cover_to_epub(
    book_bytes: bytes,
    norm_image_bytes: bytes,
    norm_ext: str,
) -> bytes:
    token = uuid.uuid4().hex[:8]
    img_mime = _COVER_MIME_MAP[norm_ext]

    with zipfile.ZipFile(io.BytesIO(book_bytes), "r") as zin:
        opf_zip_name, opf_root = _parse_epub_package(zin)
        opf_dir = posixpath.dirname(opf_zip_name.replace("\\", "/"))

        img_rel = f"images/cover_stacked_{token}.{norm_ext}"
        xhtml_rel = f"cover_stacked_{token}.xhtml"
        img_zip_path = posixpath.normpath(posixpath.join(opf_dir, img_rel)) if opf_dir else img_rel
        xhtml_zip_path = posixpath.normpath(posixpath.join(opf_dir, xhtml_rel)) if opf_dir else xhtml_rel
        img_id = f"cover-img-{token}"
        xhtml_id = f"cover-page-{token}"

        # Namespace helpers
        opf_ns_match = re.match(r"^\{([^}]+)\}", opf_root.tag)
        opf_ns = opf_ns_match.group(1) if opf_ns_match else ""
        q = (lambda name: f"{{{opf_ns}}}{name}") if opf_ns else (lambda name: name)

        manifest_el = None
        metadata_el = None
        spine_el = None
        guide_el = None
        for child in opf_root:
            lname = _local_name(child.tag)
            if lname == "manifest":
                manifest_el = child
            elif lname == "metadata":
                metadata_el = child
            elif lname == "spine":
                spine_el = child
            elif lname == "guide":
                guide_el = child

        if manifest_el is None or spine_el is None:
            raise ValueError("File EPUB không hợp lệ (thiếu <manifest> hoặc <spine> trong OPF).")

        # Strip cover-image property from older manifest items WITHOUT deleting them
        for item in manifest_el:
            if _local_name(item.tag) != "item":
                continue
            props_raw = (item.get("properties") or "").strip()
            if props_raw:
                kept = [p for p in props_raw.split() if p != "cover-image"]
                if kept:
                    item.set("properties", " ".join(kept))
                elif "properties" in item.attrib:
                    del item.attrib["properties"]

        new_img_item = lxml_etree.SubElement(manifest_el, q("item"))
        new_img_item.set("id", img_id)
        new_img_item.set("href", img_rel)
        new_img_item.set("media-type", img_mime)
        new_img_item.set("properties", "cover-image")

        new_xhtml_item = lxml_etree.SubElement(manifest_el, q("item"))
        new_xhtml_item.set("id", xhtml_id)
        new_xhtml_item.set("href", xhtml_rel)
        new_xhtml_item.set("media-type", "application/xhtml+xml")

        # Update EPUB 2 <meta name="cover" content="..."/> pointer
        if metadata_el is None:
            metadata_el = lxml_etree.Element(q("metadata"))
            opf_root.insert(0, metadata_el)
        updated_meta = False
        for el in metadata_el:
            if _local_name(el.tag) == "meta" and (el.get("name") or "").strip().lower() == "cover":
                el.set("content", img_id)
                updated_meta = True
        if not updated_meta:
            cover_meta = lxml_etree.SubElement(metadata_el, q("meta"))
            cover_meta.set("name", "cover")
            cover_meta.set("content", img_id)

        # Prepend new cover page at spine index 0 (old cover stays right behind at index 1)
        new_itemref = lxml_etree.Element(q("itemref"))
        new_itemref.set("idref", xhtml_id)
        new_itemref.set("linear", "yes")
        spine_el.insert(0, new_itemref)

        # Update optional EPUB 2 <guide> cover pointer without removing old cover files
        if guide_el is not None:
            for ref in list(guide_el):
                if _local_name(ref.tag) == "reference" and (ref.get("type") or "").strip().lower() == "cover":
                    guide_el.remove(ref)
            new_ref = lxml_etree.SubElement(guide_el, q("reference"))
            new_ref.set("type", "cover")
            new_ref.set("title", "Cover")
            new_ref.set("href", xhtml_rel)

        updated_opf_bytes = lxml_etree.tostring(
            opf_root,
            encoding="utf-8",
            xml_declaration=True,
            pretty_print=True,
        )

        cover_xhtml = f"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="vi" lang="vi">
<head>
  <title>Bìa sách</title>
  <style type="text/css">
    @page {{ margin: 0; padding: 0; }}
    html, body {{ margin: 0; padding: 0; height: 100%; width: 100%; background: #000000; }}
    .cover-wrap {{ display: flex; align-items: center; justify-content: center; height: 100vh; width: 100vw; margin: 0; padding: 0; text-align: center; }}
    img.cover-img {{ max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; display: block; margin: 0 auto; }}
  </style>
</head>
<body>
  <div class="cover-wrap">
    <img class="cover-img" src="{html.escape(img_rel)}" alt="Bìa sách" />
  </div>
</body>
</html>""".encode("utf-8")

        out_buf = io.BytesIO()
        with zipfile.ZipFile(out_buf, "w") as zout:
            # EPUB spec requires `mimetype` first and uncompressed
            mimetype_entry = _zip_find_name(zin, "mimetype")
            if mimetype_entry:
                zout.writestr("mimetype", zin.read(mimetype_entry), compress_type=zipfile.ZIP_STORED)
            else:
                zout.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)

            for info in zin.infolist():
                if info.filename == mimetype_entry or info.filename.lstrip("./").lower() == "mimetype":
                    continue
                if info.filename == opf_zip_name:
                    zout.writestr(info, updated_opf_bytes, compress_type=zipfile.ZIP_DEFLATED)
                else:
                    zout.writestr(info, zin.read(info.filename), compress_type=info.compress_type)

            zout.writestr(img_zip_path, norm_image_bytes, compress_type=zipfile.ZIP_DEFLATED)
            zout.writestr(xhtml_zip_path, cover_xhtml, compress_type=zipfile.ZIP_DEFLATED)

        return out_buf.getvalue()


def _add_cover_to_docx(
    book_bytes: bytes,
    norm_image_bytes: bytes,
    img_w: int,
    img_h: int,
) -> bytes:
    doc = Document(io.BytesIO(book_bytes))
    sec = doc.sections[0]
    page_w = int(sec.page_width or Emu(7560310))
    page_h = int(sec.page_height or Emu(10692130))
    left_m = int(sec.left_margin or Emu(914400))
    right_m = int(sec.right_margin or Emu(914400))
    top_m = int(sec.top_margin or Emu(914400))
    bottom_m = int(sec.bottom_margin or Emu(914400))

    avail_w = max(Emu(914400), page_w - left_m - right_m)
    avail_h = max(Emu(914400), page_h - top_m - bottom_m)

    scale = min(avail_w / float(max(1, img_w)), avail_h / float(max(1, img_h)))
    target_w = Emu(max(1, int(round(img_w * scale))))
    target_h = Emu(max(1, int(round(img_h * scale))))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Emu(0)
    p.paragraph_format.space_after = Emu(0)
    img_run = p.add_run()
    img_run.add_picture(io.BytesIO(norm_image_bytes), width=target_w, height=target_h)
    br_run = p.add_run()
    br_run.add_break(WD_BREAK.PAGE)

    body = doc.element.body
    body.remove(p._element)
    body.insert(0, p._element)

    out_buf = io.BytesIO()
    doc.save(out_buf)
    return out_buf.getvalue()


def add_cover_to_book(
    book_bytes: bytes,
    book_ext: str,
    image_bytes: bytes,
    canonical_image_fmt: str,
    *,
    pdf_fit: str = "match_image",
) -> tuple[bytes, str]:
    """Stack a new cover image as Page 1 / front cover, preserving any existing cover behind it."""
    norm_bytes, norm_ext, img_w, img_h = _normalize_cover_image(image_bytes, canonical_image_fmt)
    ext_lc = (book_ext or "").strip().lower()
    if ext_lc == ".pdf":
        return _add_cover_to_pdf(book_bytes, norm_bytes, img_w, img_h, pdf_fit=pdf_fit), "application/pdf"
    if ext_lc == ".epub":
        return _add_cover_to_epub(book_bytes, norm_bytes, norm_ext), "application/epub+zip"
    if ext_lc == ".docx":
        return (
            _add_cover_to_docx(book_bytes, norm_bytes, img_w, img_h),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    raise ValueError(f"Định dạng '{ext_lc}' chưa được hỗ trợ để thêm bìa.")
