from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from app.config import get_max_upload_bytes
from app.cover import VALID_PDF_FIT_MODES, add_cover_to_book, inspect_book_cover
from app.schemas import safe_filename
from app.security import (
    COVER_SUPPORTED_BOOK_EXTENSIONS,
    COVER_SUPPORTED_IMAGE_EXTENSIONS,
    MAX_COVER_IMAGE_BYTES,
    read_upload_with_limit,
    redact_sensitive_error,
    sanitize_filename,
    validate_file_signature_and_safety,
    validate_image_signature_and_safety,
)

router = APIRouter()
_COVER_SEMAPHORE = asyncio.Semaphore(2)


def _validate_book_extension(filename: str) -> tuple[str, str]:
    safe_name = sanitize_filename(filename or "sach.pdf")
    ext = Path(safe_name).suffix.lower()
    if ext not in COVER_SUPPORTED_BOOK_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Định dạng '{ext or '(không rõ)'}' chưa được hỗ trợ thêm bìa trực tiếp. "
                "Hỗ trợ: PDF, EPUB, DOCX. (File TXT không nhúng được ảnh; vui lòng chuyển DOC/PRC/TXT sang DOCX/EPUB/PDF trước.)"
            ),
        )
    return safe_name, ext


def _validate_image_extension(filename: str) -> str:
    safe_name = sanitize_filename(filename or "cover.png")
    ext = Path(safe_name).suffix.lower()
    if ext not in COVER_SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng ảnh '{ext or '(không rõ)'}' chưa được hỗ trợ. Hỗ trợ: PNG, JPG, JPEG, WEBP.",
        )
    return ext


@router.post("/api/cover/inspect")
async def inspect_cover_endpoint(file: UploadFile = File(...)):
    original_name, ext = _validate_book_extension(file.filename or "")
    content = await read_upload_with_limit(file, get_max_upload_bytes())
    await asyncio.to_thread(validate_file_signature_and_safety, content, ext)
    try:
        info = await asyncio.to_thread(inspect_book_cover, content, ext, original_name)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Không thể đọc file sách: {redact_sensitive_error(str(exc))}",
        ) from exc
    return info


@router.post("/api/cover/apply")
async def apply_cover_endpoint(
    file: UploadFile = File(...),
    cover: UploadFile = File(...),
    pdf_fit: str = Form("match_image"),
):
    original_name, book_ext = _validate_book_extension(file.filename or "")
    img_ext = _validate_image_extension(cover.filename or "")
    clean_fit = (pdf_fit or "match_image").strip().lower()
    if clean_fit not in VALID_PDF_FIT_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Chế độ căn chỉnh PDF '{clean_fit}' không hợp lệ.",
        )

    if _COVER_SEMAPHORE.locked():
        raise HTTPException(
            status_code=429,
            detail="Hệ thống đang xử lý nhiều yêu cầu thêm bìa. Vui lòng thử lại sau giây lát.",
        )
    async with _COVER_SEMAPHORE:
        book_bytes = await read_upload_with_limit(file, get_max_upload_bytes())
        await asyncio.to_thread(validate_file_signature_and_safety, book_bytes, book_ext)

        image_bytes = await read_upload_with_limit(cover, MAX_COVER_IMAGE_BYTES)
        canonical_fmt, _w, _h = await asyncio.to_thread(
            validate_image_signature_and_safety, image_bytes, img_ext
        )

        try:
            out_bytes, mime_type = await asyncio.to_thread(
                add_cover_to_book,
                book_bytes,
                book_ext,
                image_bytes,
                canonical_fmt,
                pdf_fit=clean_fit,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Không thể thêm bìa sách: {redact_sensitive_error(str(exc))}",
            ) from exc

    stem = Path(original_name).stem or "sach"
    out_filename = safe_filename(f"{stem}_bia", book_ext.lstrip("."))
    encoded_name = quote(out_filename)

    return Response(
        content=out_bytes,
        media_type=mime_type,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}",
            "Cache-Control": "no-store",
        },
    )
