"""Photo preservation, PDF order, and offline Telegram session checks."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from PIL import Image
import pypdfium2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skills.doc_scanner_skill import DocScannerTools, compile_images_to_pdf

# Import handlers without initializing the assistant, database, or output folders.
with patch("agent.PersonalAssistant"), patch("database.init_db"), \
     patch("skills.doc_scanner_skill.DocScannerTools"), \
     patch("skills.exam_cleaner_skill.ExamCleanerTools"):
    import main as bot


class TestOriginalPhotoPdf(unittest.TestCase):
    def test_originals_bypass_processing_and_pdf_follows_input_order(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for index, color in enumerate(((200, 40, 30), (30, 50, 210))):
                path = str(Path(folder) / f"{index}.png")
                Image.new("RGB", (160, 100), color).save(path)
                paths.append(path)
            before = [hashlib.sha256(Path(p).read_bytes()).digest() for p in paths]
            scanner = DocScannerTools(str(Path(folder) / "pdfs"))
            with patch("skills.doc_scanner_skill.process_document_image") as process:
                previews, output = scanner.scan_multiple_images(paths[::-1])
                single_preview, _ = scanner.scan_single_image(paths[0])
                process.assert_not_called()
            self.assertEqual(previews, paths[::-1])
            self.assertEqual(single_preview, paths[0])
            self.assertEqual(before, [hashlib.sha256(Path(p).read_bytes()).digest() for p in paths])
            with pypdfium2.PdfDocument(output) as pdf:
                self.assertEqual(len(pdf), 2)
                for index, expected in enumerate(((30, 50, 210), (200, 40, 30))):
                    page = pdf[index]
                    bitmap = page.render(scale=100 / 72)
                    rendered = bitmap.to_pil()
                    self.assertEqual(rendered.size, (160, 100))
                    np.testing.assert_allclose(rendered.getpixel((80, 50))[:3], expected, atol=3)
                    rendered.close()
                    bitmap.close()
                    page.close()

    def test_missing_page_fails_instead_of_omitting_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "photo.png")
            Image.new("RGB", (100, 100), "white").save(path)
            with self.assertRaises(FileNotFoundError):
                compile_images_to_pdf([path, str(Path(folder) / "missing.png")], str(Path(folder) / "out.pdf"))

    def test_camera_orientation_is_respected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "portrait.jpg")
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (160, 100), "red").save(path, exif=exif)
            output = compile_images_to_pdf([path], str(Path(folder) / "out.pdf"))
            with pypdfium2.PdfDocument(output) as pdf:
                page = pdf[0]
                self.assertLess(page.get_width(), page.get_height())
                page.close()


class TestPhotoSession(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.pages = []
        for page_id in (1, 2, 3):
            path = Path(self.folder.name) / f"{page_id}.png"
            Image.new("RGB", (100, 100), "white").save(path)
            self.pages.append({"id": page_id, "path": str(path)})
        bot.scan_sessions = {7: {"pages": self.pages, "next_id": 4}}
        self.update = SimpleNamespace(effective_user=SimpleNamespace(id=7), message=AsyncMock())
        self.context = SimpleNamespace(args=[], bot=AsyncMock())
        self.auth = patch.object(bot, "ALLOWED_USER_ID", "7")
        self.auth.start()
        self.addCleanup(self.auth.stop)

    async def test_order_validates_all_ids_and_preserves_stable_labels(self):
        for args in ([], ["1", "1", "2"], ["1", "2"], ["3", "2", "9"], ["oops"]):
            self.context.args = args
            await bot.order_command(self.update, self.context)
            self.assertEqual([p["id"] for p in self.pages], [1, 2, 3])
        self.context.args = ["3", "1", "2"]
        await bot.order_command(self.update, self.context)
        self.assertEqual([p["id"] for p in self.pages], [3, 1, 2])

    async def callback(self, data):
        query = AsyncMock()
        query.data = data
        query.message.text = "old controls"
        self.update.callback_query = query
        await bot.handle_callback(self.update, self.context)
        return query

    async def test_move_remove_and_undo_latest_upload_after_reorder(self):
        await self.callback("scan_up_3")
        self.assertEqual([p["id"] for p in self.pages], [1, 3, 2])
        await self.callback("scan_down_1")
        self.assertEqual([p["id"] for p in self.pages], [3, 1, 2])
        await self.callback("scan_undo")
        self.assertEqual([p["id"] for p in self.pages], [1, 2])
        await self.callback("scan_del_1")
        self.assertEqual([p["id"] for p in self.pages], [2])
        await self.callback("scan_up_2")  # Boundary press leaves order unchanged.
        self.assertEqual([p["id"] for p in self.pages], [2])

    async def test_export_uses_current_order_and_clears_successful_session(self):
        self.pages.reverse()
        scanner = DocScannerTools(str(Path(self.folder.name) / "pdfs"))
        with patch.object(bot, "doc_scanner", scanner), \
             patch.object(scanner, "scan_multiple_images", wraps=scanner.scan_multiple_images) as compile_pdf:
            await bot.finish_scan_session(7, 7, self.context)
            self.assertEqual(compile_pdf.call_args.args[0], [p["path"] for p in self.pages])
        self.assertNotIn(7, bot.scan_sessions)
        self.context.bot.send_document.assert_awaited_once()
        caption = self.context.bot.send_document.call_args.kwargs["caption"]
        self.assertIn("3 → 2 → 1", caption)

    async def test_failed_export_or_delivery_keeps_originals_for_retry(self):
        for fail_delivery in (False, True):
            scanner = Mock()
            output = Path(self.folder.name) / "out.pdf"
            output.write_bytes(b"pdf")
            if fail_delivery:
                scanner.scan_multiple_images.return_value = ([], str(output))
                self.context.bot.send_document.side_effect = RuntimeError("delivery failed")
            else:
                scanner.scan_multiple_images.side_effect = RuntimeError("export failed")
            with patch.object(bot, "doc_scanner", scanner):
                await bot.finish_scan_session(7, 7, self.context)
            self.assertIn(7, bot.scan_sessions)
            self.assertTrue(all(os.path.exists(p["path"]) for p in self.pages))


if __name__ == "__main__":
    unittest.main()
