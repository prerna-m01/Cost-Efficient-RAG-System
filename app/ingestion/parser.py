from pathlib import Path
import fitz  # PyMuPDF
from bs4 import BeautifulSoup
import markdown


class DocumentParser:
    """
    Reads PDF, HTML, and Markdown files and returns plain text.
    """

    def read_pdf(self, file_path: Path) -> str:
        text = ""

        with fitz.open(file_path) as document:
            for page in document:
                text += page.get_text()

        return text

    def read_html(self, file_path: Path) -> str:
        with open(file_path, "r", encoding="utf-8") as file:
            soup = BeautifulSoup(file, "html.parser")

        return soup.get_text(separator="\n")

    def read_markdown(self, file_path: Path) -> str:
        with open(file_path, "r", encoding="utf-8") as file:
            md_text = file.read()

        html = markdown.markdown(md_text)

        soup = BeautifulSoup(html, "html.parser")

        return soup.get_text(separator="\n")

    def parse(self, file_path: Path) -> str:

        extension = file_path.suffix.lower()

        if extension == ".pdf":
            return self.read_pdf(file_path)

        elif extension == ".html":
            return self.read_html(file_path)

        elif extension == ".md":
            return self.read_markdown(file_path)

        else:
            raise ValueError(f"Unsupported file type: {extension}")