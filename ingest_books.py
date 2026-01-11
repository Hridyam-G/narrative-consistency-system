import os
import pathway as pw

BOOK_DIR = "data/books"
OUT_PATH = "artifacts/books.csv"

rows = []
for filename in os.listdir(BOOK_DIR):
    if filename.endswith(".txt"):
        story_id = filename.replace(".txt", "")
        with open(os.path.join(BOOK_DIR, filename), "r", encoding="utf-8") as f:
            text = f.read()              # <-- missing line
            rows.append((story_id, text))

class BookSchema(pw.Schema):
    story_id: str
    text: str

books_table = pw.debug.table_from_rows(rows=rows, schema=BookSchema)

pw.io.csv.write(books_table, OUT_PATH)
pw.run()

