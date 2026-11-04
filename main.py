import os
import asyncio
import logging
import re
import time
from dotenv import load_dotenv
from telegram import Update, BotCommand, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, filters, ContextTypes

load_dotenv()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_USER_ID = os.getenv("ALLOWED_USER_ID")

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO
)
logger = logging.getLogger(__name__)

from database import init_db, get_random_mistake, mark_mistake_mastered_by_id, get_random_vocabulary, mark_vocabulary_mastered_by_id, get_vocabulary_by_id
from agent import PersonalAssistant
from skills.doc_scanner_skill import DocScannerTools
from skills.exam_cleaner_skill import ExamCleanerTools

pa = PersonalAssistant()
doc_scanner = DocScannerTools()
exam_cleaner = ExamCleanerTools(client=getattr(pa, "client", None))

# Multi-page scanning session state: { user_id: { "pages": [{"id": 1, "path": "..."}], "next_id": 2 } }
scan_sessions = {}

CLEAN_KEYWORDS = [
    "clean", "remove handwriting", "remove handwritting", "restoration",
    "去手写", "擦除", "重测", "擦掉手写", "去笔迹", "消除笔迹"
]

async def is_authorized(update: Update) -> bool:
    user_id = update.effective_user.id
    if not ALLOWED_USER_ID:
        logger.warning(f"*** ALLOWED_USER_ID is missing in .env! Public access by: {user_id} ***")
        return True
    
    if str(user_id) != str(ALLOWED_USER_ID):
        logger.warning(f"Unauthorized intrusion blocked from user: {user_id}")
        if update.message:
            await update.message.reply_text("⛔ Unauthorized. You are not the owner of this bot.")
        return False
    return True

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    welcome_message = (
        "👋 Welcome! I am 小程, your Personal Assistant.\n\n"
        "I can help you with:\n"
        "1️⃣ **Mistake Book**: Send photos of test mistakes to track them automatically.\n"
        "2️⃣ **Scheduling**: Send photos of meeting letters or flyers for 1-click Google Calendar links.\n"
        "3️⃣ **Photos to PDF**: Send `/scan` to combine original photos into a PDF and choose their order!\n"
        "4️⃣ **Exam Paper Restoration**: Send `/clean` or upload a photo/PDF with caption `clean` or `remove handwriting` to erase student answers, drafts, and red teacher marks for re-testing!\n\n"
        "💬 **You can also simply text me!** Ask questions or review past mistakes anytime."
    )
    await update.message.reply_text(welcome_message, parse_mode="Markdown")

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    help_text = (
        "🛠 **MyBoy Bot Guide**\n\n"
        "📸 **Photos & Documents**:\n"
        "• Photo alone: Logs a wrong question into Mistake Book.\n"
        "• Photo with caption `pdf` or `scan`: Creates a PDF from the original photo.\n"
        "• Photo or PDF with caption `clean` or `remove handwriting`: Erases handwriting & restores blank answer lines for re-testing!\n\n"
        "📄 **Document Scanner Commands**:\n"
        "🔹 `/scan` - Start a multi-page scanning session.\n"
        "🔹 `/pages` - Show page order and move/remove buttons.\n"
        "🔹 `/order 3 1 2` - Set PDF order using photo IDs.\n"
        "🔹 `/done` - Compile scanned pages into a single PDF.\n"
        "🔹 `/cancel_scan` - Cancel active scanning session.\n\n"
        "🧼 **Exam Restoration Commands**:\n"
        "🔹 `/clean` - Guide to restoring marked exam papers & erasing handwriting.\n"
        "🔹 `/restoration` - Alias for `/clean`.\n\n"
        "📚 **Other Commands**:\n"
        "🔹 `/analyze` - Get a breakdown of active weaknesses.\n"
        "🔹 `/help` - Show this message again."
    )
    await update.message.reply_text(help_text, parse_mode="Markdown")

async def clean_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    clean_guide = (
        "🧼 **Exam Paper Restoration Mode**\n\n"
        "Send me a **photo** or a **multi-page PDF** of your child's marked exam paper.\n\n"
        "**What I do:**\n"
        "• Purge red teacher checkmarks, score circles, and blue ink\n"
        "• Clear handwritten calculations, answers, and drafts\n"
        "• Restore clean ruled answer lines (`______`)\n"
        "• Deliver a brand-new, printable PDF ready for re-testing!\n\n"
        "💡 **Quick Tip:** You can also simply send any photo or PDF with caption `clean` or `remove handwriting`!"
    )
    await update.message.reply_text(clean_guide, parse_mode="Markdown")

async def finish_scan_session(chat_id: int, user_id: int, context: ContextTypes.DEFAULT_TYPE, message_obj=None):
    if user_id not in scan_sessions or not scan_sessions[user_id]["pages"]:
        msg = "⚠️ No scanned pages found! Send document photos first, or type `/scan` to start."
        if message_obj:
            await message_obj.reply_text(msg, parse_mode="Markdown")
        else:
            await context.bot.send_message(chat_id=chat_id, text=msg, parse_mode="Markdown")
        return

    session = scan_sessions[user_id]
    pages = session["pages"]
    count = len(pages)
    
    status_msg = await context.bot.send_message(
        chat_id=chat_id,
        text=f"⏳ Combining {count} original photo(s) into PDF..."
    )

    image_paths = [p["path"] for p in pages]
    pdf_filename = f"Document_{user_id}_{time.time_ns()}.pdf"

    loop = asyncio.get_event_loop()
    try:
        _, pdf_path = await loop.run_in_executor(
            None, doc_scanner.scan_multiple_images, image_paths, pdf_filename
        )

        with open(pdf_path, 'rb') as pdf_file:
            await context.bot.send_document(
                chat_id=chat_id,
                document=pdf_file,
                filename=pdf_filename,
                caption=f"✅ Combined **{count} original photo(s)** into one PDF.\nPhoto order: " + " → ".join(str(p["id"]) for p in pages),
                parse_mode="Markdown"
            )
        for p in pages:
            if os.path.exists(p["path"]):
                try: os.remove(p["path"])
                except OSError: pass
        del scan_sessions[user_id]
    except Exception as e:
        logger.error(f"Error during scan_multiple_images: {e}")
        await context.bot.send_message(chat_id=chat_id, text=f"❌ Error generating PDF: {e}\nYour photos are kept. Use /done to retry or /pages to review.")
    finally:
        try:
            await status_msg.delete()
        except Exception:
            pass

async def scan_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    user_id = update.effective_user.id

    if user_id in scan_sessions:
        for p in scan_sessions[user_id]["pages"]:
            if os.path.exists(p["path"]):
                try: os.remove(p["path"])
                except Exception: pass

    scan_sessions[user_id] = {"pages": [], "next_id": 1}
    welcome = (
        "📸 **Photos to PDF Mode**\n\n"
        "Send me your document photos one by one (or as an album).\n"
        "Your original photos will be used without cropping, color changes, or sharpening.\n"
        "For best quality, send images as files/documents to avoid Telegram photo compression.\n\n"
        "• Use **⬆️ / ⬇️** to move photos, or `/order 3 1 2` to set the full order.\n"
        "• Use `/pages` to review the current order. Photo IDs stay the same when moved.\n"
        "• Tap **[ 🗑 Photo ]** to remove a photo.\n"
        "• Tap **[ ↩️ Undo Last Upload ]** to discard the latest upload.\n"
        "• Tap **[ ✅ Generate PDF ]** or type `/done` when finished.\n"
        "• Tap **[ ❌ Cancel Session ]** or type `/cancel_scan` to quit."
    )
    keyboard = [
        [InlineKeyboardButton("❌ Cancel Session", callback_data="scan_cancel")]
    ]
    await update.message.reply_text(welcome, parse_mode="Markdown", reply_markup=InlineKeyboardMarkup(keyboard))

def scan_page_controls(pages):
    """Build a current PDF-order summary with stable upload IDs."""
    order = " → ".join(str(p["id"]) for p in pages) or "(no photos yet)"
    text = f"📄 PDF photo order: {order}\nTotal: {len(pages)} page(s).\n"
    text += "Photo IDs refer to the upload labels. Use /order 3 1 2 or the buttons below."
    keyboard = []
    for index, page in enumerate(pages):
        page_id = page["id"]
        row = []
        if index > 0:
            row.append(InlineKeyboardButton(f"⬆️ Photo {page_id}", callback_data=f"scan_up_{page_id}"))
        if index < len(pages) - 1:
            row.append(InlineKeyboardButton(f"⬇️ Photo {page_id}", callback_data=f"scan_down_{page_id}"))
        row.append(InlineKeyboardButton(f"🗑 Photo {page_id}", callback_data=f"scan_del_{page_id}"))
        keyboard.append(row)
    if pages:
        keyboard.append([
            InlineKeyboardButton("↩️ Undo Last Upload", callback_data="scan_undo"),
            InlineKeyboardButton("✅ Generate PDF", callback_data="scan_finish"),
        ])
    keyboard.append([InlineKeyboardButton("❌ Cancel Session", callback_data="scan_cancel")])
    return text, InlineKeyboardMarkup(keyboard)

async def pages_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    session = scan_sessions.get(update.effective_user.id)
    if session is None:
        await update.message.reply_text("No active session. Use /scan to start.")
        return
    text, markup = scan_page_controls(session["pages"])
    await update.message.reply_text(text, reply_markup=markup)

async def order_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    session = scan_sessions.get(update.effective_user.id)
    if session is None:
        await update.message.reply_text("No active session. Use /scan to start.")
        return
    pages = session["pages"]
    try:
        ids = [int(value) for value in context.args]
        if not ids or len(ids) != len(pages) or set(ids) != {p["id"] for p in pages}:
            raise ValueError
    except ValueError:
        await update.message.reply_text("Include every current photo ID exactly once, e.g. /order 3 1 2. Use /pages to see IDs.")
        return
    by_id = {p["id"]: p for p in pages}
    pages[:] = [by_id[page_id] for page_id in ids]
    await pages_command(update, context)

async def done_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    user_id = update.effective_user.id
    await finish_scan_session(update.effective_chat.id, user_id, context, message_obj=update.message)

async def cancel_scan_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    user_id = update.effective_user.id
    if user_id in scan_sessions:
        for p in scan_sessions[user_id]["pages"]:
            if os.path.exists(p["path"]):
                try: os.remove(p["path"])
                except Exception: pass
        del scan_sessions[user_id]
        await update.message.reply_text("❌ Document scanning session cancelled.")
    else:
        await update.message.reply_text("No active scanning session to cancel.")

async def parse_and_send_reply(update: Update, reply: str, image_path: str = None):
    """Parses Gemini's reply for UI ACTION routing and sends the correct native telegram payload."""
    # 1. Check for Exam Cleaner action
    clean_match = re.search(r'\[ACTION:CLEAN_EXAM\]', reply, re.IGNORECASE)
    if clean_match and image_path and os.path.exists(image_path):
        clean_reply = re.sub(r'\[ACTION:CLEAN_EXAM\]', '', reply, flags=re.IGNORECASE).strip()
        if clean_reply:
            await update.message.reply_text(clean_reply, parse_mode="Markdown")
        status_msg = await update.message.reply_text("🧼 Restoring exam paper: purging red marks, clearing answers, and restoring ruled lines...")
        loop = asyncio.get_event_loop()
        try:
            preview_p, pdf_p = await loop.run_in_executor(None, exam_cleaner.clean_photo_file, image_path)
            with open(preview_p, 'rb') as p_file:
                await update.message.reply_photo(photo=p_file, caption="✨ Restored Exam Preview (Cleaned)")
            with open(pdf_p, 'rb') as doc_file:
                await update.message.reply_document(
                    document=doc_file,
                    filename="Cleaned_Exam_Paper.pdf",
                    caption="📄 Here is your restored exam paper ready to print!"
                )
        except Exception as e:
            logger.error(f"Error restoring exam from agent action: {e}")
            await update.message.reply_text(f"❌ Failed to restore exam: {e}")
        finally:
            try: await status_msg.delete()
            except Exception: pass
        return

    # 2. Check for Document Scanner action
    scan_match = re.search(r'\[ACTION:SCAN_PDF\]', reply, re.IGNORECASE)
    if scan_match and image_path and os.path.exists(image_path):
        clean_reply = re.sub(r'\[ACTION:SCAN_PDF\]', '', reply, flags=re.IGNORECASE).strip()
        if clean_reply:
            await update.message.reply_text(clean_reply, parse_mode="Markdown")
        status_msg = await update.message.reply_text("⏳ Creating PDF from your original photo...")
        loop = asyncio.get_event_loop()
        try:
            preview_p, pdf_p = await loop.run_in_executor(None, doc_scanner.scan_single_image, image_path)
            with open(preview_p, 'rb') as p_file:
                await update.message.reply_photo(photo=p_file, caption="📸 Original photo")
            with open(pdf_p, 'rb') as doc_file:
                await update.message.reply_document(
                    document=doc_file,
                    filename="Scanned_Document.pdf",
                    caption="📄 Here is your photo as a PDF!"
                )
        except Exception as e:
            logger.error(f"Error scanning PDF from agent action: {e}")
            await update.message.reply_text(f"❌ Failed to process scan: {e}")
        finally:
            try: await status_msg.delete()
            except Exception: pass
        return

    # 3. Check for Mistake Review action
    match = re.search(r'\[ACTION:REVIEW_MISTAKE(?::(.*?))?(?::(.*?))?\]', reply, re.IGNORECASE)
    if match:
        subject = match.group(1) if match.group(1) else None
        concept = match.group(2) if match.group(2) else None
        
        mistake = get_random_mistake(subject, concept)
        clean_reply = re.sub(r'\[ACTION:REVIEW_MISTAKE.*?\]', '', reply, flags=re.IGNORECASE).strip()
        
        if mistake:
            mistake_id, m_subject, m_concept, m_text, m_summary, saved_image_path = mistake
            caption = f"📚 **Subject:** {m_subject}\n🧠 **Concept:** {m_concept}\n\n📝 **Question:**\n{m_text}"
            if clean_reply:
                caption = f"{clean_reply}\n\n{caption}"
                
            keyboard = [
                [
                    InlineKeyboardButton("✅ Mastered (Archive)", callback_data=f"mastered_{mistake_id}"),
                    InlineKeyboardButton("🔄 Keep for Now", callback_data=f"keep_{mistake_id}")
                ]
            ]
            reply_markup = InlineKeyboardMarkup(inline_keyboard=keyboard)
            
            if saved_image_path and os.path.exists(saved_image_path):
                with open(saved_image_path, 'rb') as photo:
                    await update.message.reply_photo(photo=photo, caption=caption, parse_mode="Markdown", reply_markup=reply_markup)
            else:
                await update.message.reply_text(f"Image not found, but here is the text:\n{caption}", reply_markup=reply_markup, parse_mode="Markdown")
        else:
            await update.message.reply_text(f"{clean_reply}\n\n*No active mistakes found matching that criteria!*", parse_mode="Markdown")
        return

    # 4. Check for Vocabulary Review action
    vocab_match = re.search(r'\[ACTION:REVIEW_VOCAB(?::(.*?))?\]', reply, re.IGNORECASE)
    if vocab_match:
        category = vocab_match.group(1).strip() if vocab_match.group(1) else None
        vocab = get_random_vocabulary(category)
        clean_reply = re.sub(r'\[ACTION:REVIEW_VOCAB.*?\]', '', reply, flags=re.IGNORECASE).strip()
        
        if vocab:
            v_id, v_word, v_meaning, v_translation, v_example, v_category = vocab
            caption = f"🔤 **Vocabulary Flashcard:**\n\n# {v_word}"
            if clean_reply:
                caption = f"{clean_reply}\n\n{caption}"
                
            keyboard = [
                [InlineKeyboardButton("📖 Show Meaning", callback_data=f"show_vocab_meaning_{v_id}")]
            ]
            reply_markup = InlineKeyboardMarkup(inline_keyboard=keyboard)
            await update.message.reply_text(caption, reply_markup=reply_markup, parse_mode="Markdown")
        else:
            await update.message.reply_text(f"{clean_reply}\n\n*No active vocabulary found matching that criteria!*", parse_mode="Markdown")
        return

    await update.message.reply_text(reply)

async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles incoming PDF files for multi-page exam cleaning or document processing."""
    if not await is_authorized(update): return
    doc = update.message.document
    if not doc: return

    is_pdf = doc.file_name.lower().endswith(".pdf") or (doc.mime_type and "pdf" in doc.mime_type)
    if not is_pdf:
        # If image sent as document, pass to photo handler
        await handle_photo(update, context)
        return

    os.makedirs("images", exist_ok=True)
    temp_pdf_path = f"images/temp_doc_{doc.file_id}.pdf"
    doc_file = await doc.get_file()
    await doc_file.download_to_drive(temp_pdf_path)

    user_caption = (update.message.caption or "").strip()
    status_msg = await update.message.reply_text("🧼 Cleaning PDF exam pages: removing handwriting, drafts, and restoring ruled lines...")

    loop = asyncio.get_event_loop()
    try:
        timestamp = int(time.time())
        out_pdf_name = f"Cleaned_{timestamp}_{doc.file_name}"
        previews, final_pdf = await loop.run_in_executor(
            None, exam_cleaner.clean_pdf_file, temp_pdf_path, out_pdf_name
        )

        if previews:
            with open(previews[0], 'rb') as p_file:
                await update.message.reply_photo(
                    photo=p_file,
                    caption=f"✨ **Page 1 Cleaned Preview** (Total: {len(previews)} pages)"
                )

        with open(final_pdf, 'rb') as out_file:
            await update.message.reply_document(
                document=out_file,
                filename=f"Cleaned_{doc.file_name}",
                caption=f"✅ **Restoration Complete!**\n📄 Cleaned **{len(previews)} page(s)** of answers & drafts. Ready to print like new!",
                parse_mode="Markdown"
            )
    except Exception as e:
        logger.error(f"Error cleaning PDF document: {e}")
        await update.message.reply_text(f"❌ Failed to restore PDF: {e}")
    finally:
        if os.path.exists(temp_pdf_path):
            try: os.remove(temp_pdf_path)
            except Exception: pass
        try: await status_msg.delete()
        except Exception: pass

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    user_id = update.effective_user.id
    if update.message.photo:
        photo_file = await update.message.photo[-1].get_file()
    elif update.message.document:
        photo_file = await update.message.document.get_file()
    else:
        return
    
    os.makedirs("images", exist_ok=True)
    user_caption = (update.message.caption or "").strip()

    # Route 1: Active Multi-Page Scan Session
    if user_id in scan_sessions:
        page_id = scan_sessions[user_id]["next_id"]
        scan_sessions[user_id]["next_id"] += 1
        temp_page_path = f"images/scan_sess_{user_id}_p{page_id}_{photo_file.file_id}.jpg"
        await photo_file.download_to_drive(temp_page_path)

        scan_sessions[user_id]["pages"].append({
            "id": page_id,
            "path": temp_page_path
        })

        text, markup = scan_page_controls(scan_sessions[user_id]["pages"])
        await update.message.reply_text(
            f"📸 Photo {page_id} added.\n\n{text}", reply_markup=markup
        )
        return

    # Route 2: Exam Paper Restoration (Clean Handwriting & Answers)
    is_clean_request = any(k in user_caption.lower() for k in CLEAN_KEYWORDS)
    if is_clean_request:
        temp_image_path = f"images/temp_clean_{photo_file.file_id}.jpg"
        await photo_file.download_to_drive(temp_image_path)
        status_msg = await update.message.reply_text("🧼 Restoring exam paper: purging red marks, clearing answers, and restoring lines...")
        loop = asyncio.get_event_loop()
        try:
            preview_p, pdf_p = await loop.run_in_executor(None, exam_cleaner.clean_photo_file, temp_image_path)
            with open(preview_p, 'rb') as p_file:
                await update.message.reply_photo(photo=p_file, caption="✨ Restored Exam Preview")
            with open(pdf_p, 'rb') as doc_file:
                await update.message.reply_document(
                    document=doc_file,
                    filename="Cleaned_Exam_Paper.pdf",
                    caption="📄 Restored exam paper ready to print like new!"
                )
        except Exception as e:
            logger.error(f"Error cleaning exam photo: {e}")
            await update.message.reply_text(f"❌ Failed to restore exam: {e}")
        finally:
            if os.path.exists(temp_image_path):
                try: os.remove(temp_image_path)
                except Exception: pass
            try: await status_msg.delete()
            except Exception: pass
        return

    # Route 3: Instant Single-Photo Scan via Caption Keyword
    is_scan_request = any(k in user_caption.lower() for k in ["pdf", "scan", "扫描", "转成pdf", "去阴影"])
    if is_scan_request:
        temp_image_path = f"images/temp_instant_{photo_file.file_id}.jpg"
        await photo_file.download_to_drive(temp_image_path)
        status_msg = await update.message.reply_text("📸 Creating PDF from your original photo...")
        loop = asyncio.get_event_loop()
        try:
            preview_p, pdf_p = await loop.run_in_executor(None, doc_scanner.scan_single_image, temp_image_path)
            with open(preview_p, 'rb') as p_file:
                await update.message.reply_photo(photo=p_file, caption="📸 Original photo")
            with open(pdf_p, 'rb') as doc_file:
                await update.message.reply_document(
                    document=doc_file,
                    filename="Scanned_Document.pdf",
                    caption="📄 Here is your photo as a PDF!"
                )
        except Exception as e:
            logger.error(f"Error in instant scan: {e}")
            await update.message.reply_text(f"❌ Failed to process scan: {e}")
        finally:
            if os.path.exists(temp_image_path):
                try: os.remove(temp_image_path)
                except Exception: pass
            try: await status_msg.delete()
            except Exception: pass
        return

    # Route 4: Standard Flow (Gemini Agent for Mistake Book / Calendar / Conversation)
    temp_image_path = f"images/temp_{photo_file.file_id}.jpg"
    await photo_file.download_to_drive(temp_image_path)
    status_msg = await update.message.reply_text("📸 Let me take a look at this...")

    loop = asyncio.get_event_loop()
    reply = await loop.run_in_executor(None, pa.handle_message, user_id, user_caption, temp_image_path)

    try:
        await status_msg.delete()
    except Exception:
        pass

    await parse_and_send_reply(update, reply, image_path=temp_image_path)

    if os.path.exists(temp_image_path):
        try:
            os.remove(temp_image_path)
        except Exception as e:
            logger.error(f"Failed to remove temp image: {e}")

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_authorized(update): return
    user_id = update.effective_user.id
    user_text = update.message.text
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    
    loop = asyncio.get_event_loop()
    reply = await loop.run_in_executor(None, pa.handle_message, user_id, user_text)
    
    await parse_and_send_reply(update, reply)

async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    
    if ALLOWED_USER_ID and str(update.effective_user.id) != str(ALLOWED_USER_ID):
        await query.answer("⛔ Unauthorized.", show_alert=True)
        return
        
    await query.answer()
    data = query.data
    user_id = update.effective_user.id

    # 1. Document Scanner Callbacks
    if data.startswith(("scan_up_", "scan_down_", "scan_del_")) or data == "scan_undo":
        session = scan_sessions.get(user_id)
        if session is None:
            await query.edit_message_text("No active session. Use /scan to start.")
            return
        pages = session["pages"]
        removed = None
        if data == "scan_undo":
            # Undo means the latest upload, regardless of current PDF order.
            if pages:
                removed = max(pages, key=lambda p: p["id"])
                pages.remove(removed)
        else:
            _, action, raw_id = data.split("_")
            page_id = int(raw_id)
            index = next((i for i, p in enumerate(pages) if p["id"] == page_id), None)
            if index is not None:
                if action == "del":
                    removed = pages.pop(index)
                else:
                    target = index + (-1 if action == "up" else 1)
                    if 0 <= target < len(pages):
                        pages[index], pages[target] = pages[target], pages[index]
        if removed and os.path.exists(removed["path"]):
            try: os.remove(removed["path"])
            except OSError: pass
        text, markup = scan_page_controls(pages)
        # An old button may already be at the boundary or refer to a removed photo.
        if query.message.text != text or query.message.reply_markup != markup:
            await query.edit_message_text(text, reply_markup=markup)
        return

    elif data == "scan_finish":
        await finish_scan_session(query.message.chat_id, user_id, context)
        return

    elif data == "scan_cancel":
        if user_id in scan_sessions:
            for p in scan_sessions[user_id]["pages"]:
                if os.path.exists(p["path"]):
                    try: os.remove(p["path"])
                    except Exception: pass
            del scan_sessions[user_id]
        await query.edit_message_text("❌ Document scanning session cancelled.")
        return

    # 2. Mistake Book Callbacks
    if data.startswith("mastered_"):
        mistake_id = int(data.split("_")[1])
        mark_mistake_mastered_by_id(mistake_id)
        
        try:
            await query.edit_message_caption(
                caption=query.message.caption + "\n\n🎉 **MARKED AS MASTERED! (Archived)**",
                parse_mode="Markdown",
                reply_markup=None
            )
        except Exception:
            await query.edit_message_text(
                text=query.message.text + "\n\n🎉 **MARKED AS MASTERED! (Archived)**",
                parse_mode="Markdown",
                reply_markup=None
            )
            
        chat_id = query.message.chat_id
        await context.bot.send_dice(chat_id=chat_id, emoji='🎰')
        
        await context.bot.send_chat_action(chat_id=chat_id, action='typing')
        loop = asyncio.get_event_loop()
        praise_text = await loop.run_in_executor(None, pa.generate_praise)
        
        await context.bot.send_message(chat_id=chat_id, text="🎆")
        await context.bot.send_message(chat_id=chat_id, text=f"*{praise_text}*", parse_mode="Markdown")
    elif data.startswith("keep_"):
        try:
            await query.edit_message_caption(
                caption=query.message.caption + "\n\n🕒 **KEPT FOR LATER REVIEW**",
                parse_mode="Markdown",
                reply_markup=None
            )
        except Exception:
            await query.edit_message_text(
                text=query.message.text + "\n\n🕒 **KEPT FOR LATER REVIEW**",
                parse_mode="Markdown",
                reply_markup=None
            )
    elif data.startswith("show_vocab_meaning_"):
        vocab_id = int(data.split("_")[3])
        vocab = get_vocabulary_by_id(vocab_id)
        if vocab:
            v_word, v_meaning, v_translation, v_example = vocab
            new_text = f"🔤 **Vocabulary Flashcard:**\n\n# {v_word}\n\n📖 **Meaning:** {v_meaning}\n🇨🇳 **Translation:** {v_translation}\n📝 **Example:** {v_example}"
            
            keyboard = [
                [
                    InlineKeyboardButton("✅ Knew it (Mastered)", callback_data=f"mastered_vocab_{vocab_id}"),
                    InlineKeyboardButton("❌ Forgot (Keep)", callback_data=f"keep_vocab_{vocab_id}")
                ]
            ]
            reply_markup = InlineKeyboardMarkup(inline_keyboard=keyboard)
            await query.edit_message_text(text=new_text, parse_mode="Markdown", reply_markup=reply_markup)
    elif data.startswith("mastered_vocab_"):
        vocab_id = int(data.split("_")[2])
        mark_vocabulary_mastered_by_id(vocab_id)
        
        await query.edit_message_text(
            text=query.message.text + "\n\n🎉 **MARKED AS MASTERED! (Archived)**",
            parse_mode="Markdown",
            reply_markup=None
        )
        
        chat_id = query.message.chat_id
        await context.bot.send_dice(chat_id=chat_id, emoji='🎰')
        
        await context.bot.send_chat_action(chat_id=chat_id, action='typing')
        loop = asyncio.get_event_loop()
        praise_text = await loop.run_in_executor(None, pa.generate_praise)
        
        await context.bot.send_message(chat_id=chat_id, text="🎆")
        await context.bot.send_message(chat_id=chat_id, text=f"*{praise_text}*", parse_mode="Markdown")
    elif data.startswith("keep_vocab_"):
        await query.edit_message_text(
            text=query.message.text + "\n\n🕒 **KEPT FOR LATER REVIEW**",
            parse_mode="Markdown",
            reply_markup=None
        )

async def post_init(application: Application):
    await application.bot.set_my_commands([
        BotCommand("start", "Restart 小程"),
        BotCommand("help", "See capabilities"),
        BotCommand("clean", "Restore exam paper (remove handwriting)"),
        BotCommand("restoration", "Alias for /clean"),
        BotCommand("scan", "Combine original photos into PDF"),
        BotCommand("pages", "Review and move PDF pages"),
        BotCommand("order", "Set photo order, e.g. /order 3 1 2"),
        BotCommand("done", "Generate PDF from scanned pages"),
        BotCommand("cancel_scan", "Cancel scanning session"),
    ])

init_db()

def main():
    if not TELEGRAM_BOT_TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN is missing in .env")
        return

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).post_init(post_init).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clean", clean_command))
    app.add_handler(CommandHandler("restoration", clean_command))
    app.add_handler(CommandHandler("scan", scan_command))
    app.add_handler(CommandHandler("pages", pages_command))
    app.add_handler(CommandHandler("order", order_command))
    app.add_handler(CommandHandler("done", done_command))
    app.add_handler(CommandHandler("cancel_scan", cancel_scan_command))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_document))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(CallbackQueryHandler(handle_callback))

    logger.info("Starting Agentic Orchestrator with Exam Cleaner and Document Scanner...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
