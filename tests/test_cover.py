from __future__ import annotations

import io
import unittest
import zipfile

import pymupdf
from docx import Document
from ebooklib import epub
from fastapi.testclient import TestClient
from lxml import etree as lxml_etree

from app.cover import add_cover_to_book, inspect_book_cover
from app.main import app


def _make_solid_image(width: int, height: int, color: int, fmt: str = "png") -> bytes:
    pm = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), 0)
    pm.clear_with(color)
    if fmt == "jpeg":
        return pm.tobytes("jpeg", jpg_quality=90)
    return pm.tobytes("png")


def _make_sample_pdf_with_cover_and_toc() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=400, height=600)
    old_img = _make_solid_image(120, 180, 180, "png")
    p1.insert_image(p1.rect, stream=old_img)
    p2 = doc.new_page(width=400, height=600)
    p2.insert_text((72, 100), "Chapter 1 body content")
    doc.set_toc([
        [1, "Old Cover", 1],
        [1, "Chapter 1", 2],
    ])
    return doc.tobytes()


def _make_sample_epub_with_cover() -> bytes:
    book = epub.EpubBook()
    book.set_identifier("test-cover-epub")
    book.set_title("Truyện có bìa cũ")
    book.set_language("vi")
    old_cover = _make_solid_image(100, 150, 90, "jpeg")
    book.set_cover("old_cover.jpg", old_cover, create_page=True)
    ch1 = epub.EpubHtml(title="Chương 1", file_name="ch1.xhtml", lang="vi")
    ch1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Chương 1</h1><p>Nội dung truyện.</p></body></html>'
    )
    book.add_item(ch1)
    book.spine = ["cover", "nav", ch1]
    book.toc = [ch1]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    buf = io.BytesIO()
    epub.write_epub(buf, book)
    return buf.getvalue()


def _make_sample_docx_with_cover() -> bytes:
    doc = Document()
    old_img = _make_solid_image(100, 120, 110, "png")
    doc.add_picture(io.BytesIO(old_img))
    doc.add_paragraph("Chương 1: Khởi đầu của câu chuyện.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class BookCoverTests(unittest.TestCase):
    def test_pdf_cover_stacking_modes_and_toc_shift(self):
        pdf_bytes = _make_sample_pdf_with_cover_and_toc()
        info = inspect_book_cover(pdf_bytes, ".pdf", "book.pdf")
        self.assertEqual(info["format"], "pdf")
        self.assertEqual(info["page_count"], 2)
        self.assertTrue(info["has_existing_cover"])
        self.assertTrue((info["existing_preview_data_url"] or "").startswith("data:image/jpeg;base64,"))

        # Wide cover image (600x400 -> aspect 1.5)
        wide_png = _make_solid_image(600, 400, 40, "png")

        # 1. match_image -> Page 1 height matches ref (600pt), width matches aspect (900pt)
        out_match, mime = add_cover_to_book(pdf_bytes, ".pdf", wide_png, "png", pdf_fit="match_image")
        self.assertEqual(mime, "application/pdf")
        with pymupdf.open(stream=out_match, filetype="pdf") as out_doc:
            self.assertEqual(out_doc.page_count, 3)
            self.assertAlmostEqual(out_doc[0].rect.height, 600.0, delta=1.0)
            self.assertAlmostEqual(out_doc[0].rect.width, 900.0, delta=2.0)
            # Old Page 1 preserved at Page 2 with its image; Chapter 1 text at Page 3
            self.assertGreater(len(out_doc[1].get_images()), 0)
            self.assertIn("Chapter 1 body content", out_doc[2].get_text())
            # TOC bookmarks shifted by +1
            toc = out_doc.get_toc()
            self.assertEqual(toc[0][2], 2)
            self.assertEqual(toc[1][2], 3)

        # 2. fit_page -> Page 1 keeps original 400x600 dimensions
        out_fit, _ = add_cover_to_book(pdf_bytes, ".pdf", wide_png, "png", pdf_fit="fit_page")
        with pymupdf.open(stream=out_fit, filetype="pdf") as out_doc:
            self.assertEqual(out_doc.page_count, 3)
            self.assertAlmostEqual(out_doc[0].rect.width, 400.0, delta=1.0)
            self.assertAlmostEqual(out_doc[0].rect.height, 600.0, delta=1.0)

        # 3. fill_page -> center-cropped full bleed matching 400x600 dimensions
        out_fill, _ = add_cover_to_book(pdf_bytes, ".pdf", wide_png, "png", pdf_fit="fill_page")
        with pymupdf.open(stream=out_fill, filetype="pdf") as out_doc:
            self.assertEqual(out_doc.page_count, 3)
            self.assertAlmostEqual(out_doc[0].rect.width, 400.0, delta=1.0)
            self.assertAlmostEqual(out_doc[0].rect.height, 600.0, delta=1.0)
            self.assertGreater(len(out_doc[0].get_images()), 0)

    def test_epub_cover_stacking_preserves_old_cover_and_updates_metadata(self):
        epub_bytes = _make_sample_epub_with_cover()
        info = inspect_book_cover(epub_bytes, ".epub", "novel.epub")
        self.assertEqual(info["format"], "epub")
        self.assertTrue(info["has_existing_cover"])
        self.assertTrue((info["existing_preview_data_url"] or "").startswith("data:image/jpeg;base64,"))

        new_cover = _make_solid_image(120, 180, 220, "jpeg")
        out_epub, mime = add_cover_to_book(epub_bytes, ".epub", new_cover, "jpeg")
        self.assertEqual(mime, "application/epub+zip")

        with zipfile.ZipFile(io.BytesIO(out_epub), "r") as zf:
            names = zf.namelist()
            # mimetype must be first and uncompressed
            self.assertEqual(names[0], "mimetype")
            self.assertEqual(zf.getinfo("mimetype").compress_type, zipfile.ZIP_STORED)
            # Old cover image still present in archive
            self.assertTrue(any("old_cover.jpg" in n for n in names))
            # Parse updated OPF
            opf_name = next(n for n in names if n.lower().endswith(".opf"))
            opf_root = lxml_etree.fromstring(zf.read(opf_name))
            ns_strip = lambda tag: tag.split("}", 1)[-1]

            cover_img_items = [
                el for el in opf_root.iter()
                if ns_strip(el.tag) == "item" and "cover-image" in (el.get("properties") or "").split()
            ]
            # Only the NEW cover image has properties="cover-image"
            self.assertEqual(len(cover_img_items), 1)
            new_cover_id = cover_img_items[0].get("id")
            self.assertTrue(new_cover_id.startswith("cover-img-"))

            meta_covers = [
                el for el in opf_root.iter()
                if ns_strip(el.tag) == "meta" and (el.get("name") or "").lower() == "cover"
            ]
            self.assertTrue(meta_covers)
            self.assertTrue(all(m.get("content") == new_cover_id for m in meta_covers))

            spine_refs = [el.get("idref") for el in opf_root.iter() if ns_strip(el.tag) == "itemref"]
            self.assertTrue(spine_refs[0].startswith("cover-page-"))
            # Old cover page remains right behind the new cover at spine index 1
            self.assertEqual(spine_refs[1], "cover")

    def test_docx_cover_stacking_prepends_cover_and_keeps_content(self):
        docx_bytes = _make_sample_docx_with_cover()
        info = inspect_book_cover(docx_bytes, ".docx", "story.docx")
        self.assertEqual(info["format"], "docx")
        self.assertTrue(info["has_existing_cover"])
        self.assertTrue((info["existing_preview_data_url"] or "").startswith("data:image/jpeg;base64,"))

        new_cover = _make_solid_image(200, 300, 30, "png")
        out_docx, mime = add_cover_to_book(docx_bytes, ".docx", new_cover, "png")
        self.assertEqual(
            mime,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        out_doc = Document(io.BytesIO(out_docx))
        self.assertEqual(len(out_doc.inline_shapes), 2)
        first_xml = out_doc.paragraphs[0]._element.xml
        self.assertIn("blip", first_xml)
        self.assertIn('w:type="page"', first_xml)
        all_text = "\n".join(p.text for p in out_doc.paragraphs)
        self.assertIn("Chương 1: Khởi đầu của câu chuyện.", all_text)

    def test_cover_api_endpoints_and_security_validation(self):
        client = TestClient(app)

        # HTML tab present
        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("tabBtnCover", home.text)
        self.assertIn("coverTabPanel", home.text)

        pdf_bytes = _make_sample_pdf_with_cover_and_toc()
        cover_png = _make_solid_image(120, 180, 60, "png")

        # Valid inspect
        r_ins = client.post(
            "/api/cover/inspect",
            files={"file": ("truyen_hay.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )
        self.assertEqual(r_ins.status_code, 200)
        ins = r_ins.json()
        self.assertTrue(ins["has_existing_cover"])
        self.assertEqual(ins["page_count"], 2)

        # Valid apply
        r_app = client.post(
            "/api/cover/apply",
            files={
                "file": ("truyen_hay.pdf", io.BytesIO(pdf_bytes), "application/pdf"),
                "cover": ("bia.png", io.BytesIO(cover_png), "image/png"),
            },
            data={"pdf_fit": "fit_page"},
        )
        self.assertEqual(r_app.status_code, 200)
        self.assertIn("truyen_hay_bia.pdf", r_app.headers.get("content-disposition", ""))
        self.assertEqual(r_app.headers.get("cache-control"), "no-store")
        with pymupdf.open(stream=r_app.content, filetype="pdf") as out_doc:
            self.assertEqual(out_doc.page_count, 3)

        # Reject unsupported book format (.txt)
        r_txt = client.post(
            "/api/cover/inspect",
            files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
        )
        self.assertEqual(r_txt.status_code, 400)

        # Reject spoofed image bytes disguised as .png
        r_spoof = client.post(
            "/api/cover/apply",
            files={
                "file": ("truyen_hay.pdf", io.BytesIO(pdf_bytes), "application/pdf"),
                "cover": ("fake.png", io.BytesIO(b"MZ_not_a_png"), "image/png"),
            },
            data={"pdf_fit": "match_image"},
        )
        self.assertEqual(r_spoof.status_code, 400)

        # Reject invalid pdf_fit
        r_fit = client.post(
            "/api/cover/apply",
            files={
                "file": ("truyen_hay.pdf", io.BytesIO(pdf_bytes), "application/pdf"),
                "cover": ("bia.png", io.BytesIO(cover_png), "image/png"),
            },
            data={"pdf_fit": "stretch_weird"},
        )
        self.assertEqual(r_fit.status_code, 400)


if __name__ == "__main__":
    unittest.main()
