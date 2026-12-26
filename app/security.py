from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Final

from fastapi import HTTPException, UploadFile
from lxml import etree as lxml_etree

JOB_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
MAX_CUSTOM_NOTES_CHARS: Final[int] = 5000
MAX_TEXT_RAW_CHARS: Final[int] = 150000

MAX_ZIP_ENTRIES: Final[int] = 2000
MAX_ZIP_UNCOMPRESSED_BYTES: Final[int] = 300 * 1024 * 1024
MAX_ZIP_COMPRESSION_RATIO: Final[float] = 100.0
MIN_RATIO_CHECK_UNCOMPRESSED: Final[int] = 20 * 1024 * 1024

COVER_SUPPORTED_BOOK_EXTENSIONS: Final[frozenset[str]] = frozenset({".pdf", ".epub", ".docx"})
COVER_SUPPORTED_IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MAX_COVER_IMAGE_BYTES: Final[int] = 20 * 1024 * 1024
MAX_COVER_IMAGE_PIXELS: Final[int] = 80_000_000

_CONTROL_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RESERVED_XML_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<(/?(?:TITLE|TRANSLATION|FOOTNOTES|GLOSSARY_JSON|BOOK_TITLE|AUTHOR))\b([^>]*)>",
    re.IGNORECASE,
)
_XML_UNSAFE_DECL_RE: Final[re.Pattern[bytes]] = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_XML_ENTITY_DECL_RE: Final[re.Pattern[bytes]] = re.compile(rb"<!ENTITY\b", re.IGNORECASE)
_ZIP_XML_CHECK_EXTS: Final[tuple[str, ...]] = (".xml", ".opf", ".ncx", ".rels")
_MAX_ZIP_XML_CHECK_BYTES: Final[int] = 10 * 1024 * 1024
_SECRET_API_KEY_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{16,}|sk-[0-9A-Za-z_-]{16,})\b")
_SECRET_BEARER_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_SECRET_QUERY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)([?&](?:key|api_key|token|access_token|secret)=)[^&\s'\"<>]+"
)
_SECRET_URL_USERINFO_RE: Final[re.Pattern[str]] = re.compile(r"(https?://)[^/@\s]+@")
_WIN_USER_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?i)([A-Za-z]:\\Users\\)[^\\/\s'\";<>]+")
_UNIX_USER_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(/(?:Users|home)/)[^/\s'\";<>]+")

_EXEC_MAGIC_PREFIXES: Final[tuple[bytes, ...]] = (
    b"MZ",
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
)
_OLE2_MAGIC: Final[bytes] = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"
_PALMDB_MAGIC_TYPES: Final[set[bytes]] = {b"BOOKMOBI", b"TEXtREAd", b"PNRdPPrs"}


def validate_job_id(job_id: str) -> str:
    """Validate that job_id matches safe alphanumeric/dash/underscore format."""
    clean = (job_id or "").strip()
    if not JOB_ID_RE.fullmatch(clean):
        raise HTTPException(status_code=400, detail="Mã tác vụ (job_id) không hợp lệ.")
    return clean


def sanitize_filename(filename: str, fallback: str = "truyen.txt") -> str:
    """Strip directory traversal segments and control chars, keeping a safe basename."""
    raw = _CONTROL_CHARS_RE.sub("", (filename or "").strip())
    normalized = raw.replace("\\", "/")
    base = PurePosixPath(normalized).name.strip()
    base = base.lstrip(".") if base in {".", ".."} else base
    if not base or base in {".", ".."}:
        return fallback
    if len(base) > 180:
        stem = Path(base).stem[:150] or "truyen"
        suffix = Path(base).suffix[:20]
        return f"{stem}{suffix}"
    return base


async def read_upload_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    """Read an UploadFile in 1 MB chunks, aborting immediately with 413 if it exceeds max_bytes."""
    chunk_size = 1024 * 1024
    buf = bytearray()
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            max_mb = max(1, int(round(max_bytes / (1024 * 1024))))
            raise HTTPException(
                status_code=413,
                detail=f"File vượt quá giới hạn dung lượng tối đa ({max_mb} MB).",
            )
        buf.extend(chunk)
    return bytes(buf)


def _inspect_zip_container(content: bytes, ext: str) -> None:
    """Verify ZIP integrity, block Zip-slip/Zip-bomb payloads, and check EPUB/DOCX structure."""
    if not zipfile.is_zipfile(io.BytesIO(content)):
        raise HTTPException(status_code=400, detail=f"File {ext} không phải cấu trúc nén ZIP hợp lệ.")

    try:
        with zipfile.ZipFile(io.BytesIO(content), "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise HTTPException(
                    status_code=400,
                    detail=f"File {ext} chứa quá nhiều mục nén ({len(infos)}), có thể bị lỗi hoặc không an toàn.",
                )

            total_uncompressed = 0
            names_lower: set[str] = set()
            for info in infos:
                norm_name = (info.filename or "").replace("\\", "/")
                if (
                    norm_name.startswith("/")
                    or re.match(r"^[A-Za-z]:", norm_name)
                    or ".." in PurePosixPath(norm_name).parts
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"File {ext} chứa đường dẫn nén không an toàn ('{info.filename}').",
                    )

                uncomp_size = max(0, int(info.file_size or 0))
                comp_size = max(0, int(info.compress_size or 0))
                total_uncompressed += uncomp_size
                if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Dung lượng giải nén của file {ext} vượt mức an toàn (nghi ngờ Zip bomb).",
                    )
                if (
                    comp_size > 0
                    and uncomp_size > MIN_RATIO_CHECK_UNCOMPRESSED
                    and (uncomp_size / comp_size) > MAX_ZIP_COMPRESSION_RATIO
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Tỷ lệ nén của file {ext} bất thường (nghi ngờ Zip bomb).",
                    )
                if (
                    norm_name.lower().endswith(_ZIP_XML_CHECK_EXTS)
                    and uncomp_size <= _MAX_ZIP_XML_CHECK_BYTES
                ):
                    entry_bytes = zf.read(info)
                    if _XML_ENTITY_DECL_RE.search(entry_bytes):
                        raise HTTPException(
                            status_code=400,
                            detail=f"File {ext} chứa khai báo XML ENTITY không an toàn ('{info.filename}').",
                        )
                names_lower.add(norm_name.lstrip("./").lower())
    except HTTPException:
        raise
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail=f"File {ext} bị hỏng cấu trúc ZIP.") from exc

    if ext == ".epub":
        if "mimetype" not in names_lower and "meta-inf/container.xml" not in names_lower:
            raise HTTPException(status_code=400, detail="File .epub không hợp lệ (thiếu cấu trúc EPUB chuẩn).")
    elif ext == ".docx":
        if "word/document.xml" not in names_lower and "[content_types].xml" not in names_lower:
            raise HTTPException(status_code=400, detail="File .docx không hợp lệ (thiếu cấu trúc DOCX chuẩn).")


def validate_file_signature_and_safety(content: bytes, ext: str) -> None:
    """Validate magic bytes and structural safety for uploaded novel files."""
    if not content:
        raise HTTPException(status_code=400, detail="File tải lên bị rỗng.")

    if any(content.startswith(sig) for sig in _EXEC_MAGIC_PREFIXES):
        raise HTTPException(status_code=400, detail="Từ chối file thực thi/nhị phân không hợp lệ.")

    if ext == ".pdf":
        if b"%PDF-" not in content[:1024]:
            raise HTTPException(status_code=400, detail="File .pdf không hợp lệ (sai chữ ký PDF hoặc bị đổi đuôi).")
        return

    if ext == ".doc":
        if not content.startswith(_OLE2_MAGIC):
            raise HTTPException(status_code=400, detail="File .doc không hợp lệ (không đúng định dạng OLE2 Word).")
        return

    if ext in {".epub", ".docx"}:
        _inspect_zip_container(content, ext)
        return

    if ext in {".prc", ".mobi"}:
        if len(content) < 78:
            raise HTTPException(status_code=400, detail=f"File {ext} quá nhỏ hoặc không đúng định dạng PalmDOC/MOBI.")
        pdb_type = content[60:68]
        if pdb_type not in _PALMDB_MAGIC_TYPES and b"MOBI" not in content[:4096]:
            raise HTTPException(status_code=400, detail=f"File {ext} không hợp lệ (thiếu header PalmDOC/MOBI).")
        return

    if ext == ".txt":
        if content.startswith((b"%PDF-", _OLE2_MAGIC, b"PK\x03\x04")):
            raise HTTPException(status_code=400, detail="File .txt thực chất là file nhị phân/tài liệu bị đổi đuôi.")
        is_utf16_or_32 = content.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00"))
        if not is_utf16_or_32 and b"\x00" in content[:65536]:
            raise HTTPException(status_code=400, detail="File .txt chứa byte nhị phân (NULL) không hợp lệ.")
        return

    raise HTTPException(status_code=400, detail=f"Định dạng '{ext}' chưa được hỗ trợ.")


def validate_image_signature_and_safety(content: bytes, ext: str) -> tuple[str, int, int]:
    """Validate magic bytes and raster integrity for cover images, blocking bombs and executables."""
    if not content:
        raise HTTPException(status_code=400, detail="File ảnh bìa bị rỗng.")
    if any(content.startswith(sig) for sig in _EXEC_MAGIC_PREFIXES):
        raise HTTPException(status_code=400, detail="Từ chối file thực thi/nhị phân giả mạo ảnh.")

    ext_lc = (ext or "").strip().lower()
    if ext_lc not in COVER_SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng ảnh '{ext_lc}' chưa được hỗ trợ. Hỗ trợ: PNG, JPG, JPEG, WEBP.",
        )

    if ext_lc == ".png":
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise HTTPException(status_code=400, detail="File .png không hợp lệ (sai chữ ký PNG).")
        canonical_fmt = "png"
    elif ext_lc in {".jpg", ".jpeg"}:
        if not content.startswith(b"\xff\xd8\xff"):
            raise HTTPException(status_code=400, detail=f"File {ext_lc} không hợp lệ (sai chữ ký JPEG).")
        canonical_fmt = "jpeg"
    elif ext_lc == ".webp":
        if len(content) < 12 or content[:4] != b"RIFF" or content[8:12] != b"WEBP":
            raise HTTPException(status_code=400, detail="File .webp không hợp lệ (sai chữ ký WEBP).")
        canonical_fmt = "webp"
    else:
        raise HTTPException(status_code=400, detail=f"Định dạng ảnh '{ext_lc}' chưa được hỗ trợ.")

    try:
        if canonical_fmt == "webp":
            try:
                from PIL import Image  # type: ignore
                import io

                with Image.open(io.BytesIO(content)) as img:
                    width, height = img.size
            except ImportError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Backend chưa cài Pillow để giải mã ảnh .webp trực tiếp. Vui lòng dùng trình duyệt (tự chuyển .webp → .png) hoặc chọn ảnh .png/.jpg.",
                ) from exc
        else:
            import pymupdf

            pm = pymupdf.Pixmap(content)
            width = int(pm.width)
            height = int(pm.height)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Không thể giải mã file ảnh bìa (file bị hỏng).") from exc

    if width < 1 or height < 1:
        raise HTTPException(status_code=400, detail="Kích thước ảnh bìa không hợp lệ.")
    if width * height > MAX_COVER_IMAGE_PIXELS:
        raise HTTPException(
            status_code=400,
            detail="Độ phân giải ảnh bìa quá lớn (vượt giới hạn an toàn 80 MP).",
        )
    return canonical_fmt, width, height


def sanitize_text_for_llm(text: str, *, escape_xml_delimiters: bool = True) -> str:
    """Remove dangerous control bytes and neutralize reserved prompt XML delimiter tags."""
    cleaned = _CONTROL_CHARS_RE.sub("", text or "")
    if escape_xml_delimiters and cleaned:
        cleaned = _RESERVED_XML_TAG_RE.sub(lambda m: f"＜{m.group(1)}{m.group(2)}＞", cleaned)
    return cleaned


def redact_sensitive_error(message: str) -> str:
    """Scrub API keys, bearer tokens, credentialed URLs, and OS usernames from user-facing errors."""
    text = str(message or "")
    if not text:
        return ""
    text = _SECRET_API_KEY_RE.sub("[REDACTED_KEY]", text)
    text = _SECRET_BEARER_RE.sub(r"\1[REDACTED_TOKEN]", text)
    text = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", text)
    text = _SECRET_URL_USERINFO_RE.sub(r"\1[REDACTED]@", text)
    text = _WIN_USER_PATH_RE.sub(r"\1[user]", text)
    text = _UNIX_USER_PATH_RE.sub(r"\1[user]", text)
    return text


def parse_xml_safely(xml_bytes: bytes, *, max_bytes: int = 10 * 1024 * 1024) -> ET.Element:
    """Parse untrusted XML bytes while blocking DTDs, external entities, and entity-expansion bombs."""
    if len(xml_bytes) > max_bytes:
        raise ValueError(f"XML payload exceeds limit ({len(xml_bytes)} > {max_bytes} bytes).")
    if _XML_UNSAFE_DECL_RE.search(xml_bytes):
        raise ValueError("Rejected XML containing DOCTYPE or ENTITY declaration.")
    parser = lxml_etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        dtd_validation=False,
        huge_tree=False,
        remove_comments=True,
        remove_pis=True,
    )
    return lxml_etree.fromstring(xml_bytes, parser=parser)
