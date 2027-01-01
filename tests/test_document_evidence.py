"""In-memory PDF and DOCX fixtures exercise the document readers without a renderer."""
from io import BytesIO
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from loghawk.api.services import evidence_parser as parser
from loghawk.api.services import evidence_type_store as catalog
from loghawk.api.services.pdf_extraction import PDFExtractionResult, PDFPage


def pdf(*pages):
    """Build a small PDF with a real font, content streams and cross-reference table."""
    kids = b" ".join(b"%d 0 R" % (4 + i * 2) for i in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages)),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for content in pages:
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 320 300] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (len(objects) + 2)
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    stream = BytesIO()
    stream.write(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(stream.tell())
        stream.write(b"%d 0 obj\n" % index + obj + b"\nendobj\n")
    start = stream.tell()
    stream.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        stream.write(b"%010d 00000 n \n" % offset)
    stream.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
                 % (len(objects) + 1, start))
    stream.seek(0)
    return stream


_TABLE_PAGE = b"""BT /F1 13 Tf 45 264 Td (Payment requests) Tj ET
40 180 240 60 re S
40 210 m 280 210 l S 180 180 m 180 240 l S
BT /F1 12 Tf 46 220 Td (Service) Tj 142 0 Td (Status) Tj ET
BT /F1 12 Tf 46 190 Td (payment) Tj 142 0 Td (503) Tj ET
BT /F1 12 Tf 45 150 Td (After table) Tj ET
"""
_IMAGE_PAGE = b"q 35 0 0 35 10 10 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI Q\n"
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def archive(**parts):
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as package:
        for name, data in parts.items():
            package.writestr(name, data)
    stream.seek(0)
    return stream


def docx(body, styles=None, namespace=_W):
    parts = {
        "word/document.xml": (
            f'<w:document xmlns:w="{namespace}"><w:body>{body}</w:body></w:document>'
        )
    }
    if styles:
        parts["word/styles.xml"] = f'<w:styles xmlns:w="{namespace}">{styles}</w:styles>'
    return archive(**parts)


def paragraph(text, style=None):
    style_tag = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{style_tag}<w:r><w:t>{text}</w:t></w:r></w:p>"


class PDFTests(unittest.TestCase):
    def setUp(self):
        engine = patch.object(parser.config, "LH_EVIDENCE_PDF_ENGINE", "pdfplumber")
        engine.start()
        self.addCleanup(engine.stop)

    def test_page_order_table_rows_and_engine(self):
        stream = pdf(_TABLE_PAGE, b"BT /F1 12 Tf 45 150 Td (Page two) Tj ET")
        records = parser.parse_evidence(stream, ".PDF", evidence_type="document-pdf", filename="case.pdf")
        self.assertFalse(stream.closed)
        self.assertEqual([r.record_number for r in records], [1, 2, 3, 4, 5])
        self.assertEqual([r.record_kind for r in records],
                         ["page_text", "table_row", "table_row", "page_text", "page_text"])
        self.assertEqual([r.fields["text"] for r in records if "text" in r.fields],
                         ["Payment requests", "After table", "Page two"])
        self.assertEqual(records[1].fields["cells"], ["Service", "Status"])
        self.assertEqual(records[2].fields, {
            "columns": ["Service", "Status"], "columns_inferred": True, "cells": ["payment", "503"],
        })
        self.assertEqual(records[-1].location["page_number"], 2)
        location = records[2].location
        self.assertTrue(location["engine_version"])
        self.assertEqual(location, {
            "filename": "case.pdf", "engine": "pdfplumber", "engine_version": location["engine_version"],
            "page_number": 1, "table_number": 1, "row_number": 2,
        })

    def test_keep_first_row_when_no_clear_headers(self):
        stream = pdf(_TABLE_PAGE.replace(b"(Service)", b"(001)").replace(b"(Status)", b"(200)"))
        rows = [r for r in parser.parse_evidence(stream, "pdf") if r.record_kind == "table_row"]
        self.assertEqual(rows[0].fields, {"columns": [], "cells": ["001", "200"]})
        self.assertEqual(rows[1].location["row_number"], 2)

    def test_image_and_blank_pages_are_reported(self):
        records = parser.parse_evidence(pdf(_IMAGE_PAGE, b"", _TABLE_PAGE), "pdf")
        self.assertEqual([r.record_kind for r in records[:2]], ["extraction_warning"] * 2)
        self.assertIn("OCR", records[0].fields["warning"])
        self.assertIn("No extractable text", records[1].fields["warning"])
        self.assertEqual(records[2].location["page_number"], 3)

    def test_unknown_engine_only_affects_pdf(self):
        with patch.object(parser.config, "LH_EVIDENCE_PDF_ENGINE", "unknown"):
            with self.assertRaisesRegex(ValueError, "LH_EVIDENCE_PDF_ENGINE"):
                parser.parse_evidence(pdf(_TABLE_PAGE), "pdf")
            self.assertEqual(parser.parse_evidence(BytesIO(b"{}"), "json")[0].fields, {})
            self.assertEqual(parser.parse_evidence(docx(paragraph("Word")), "docx")[0].fields["text"], "Word")

    def test_common_contract_and_decoded_byte_limit(self):
        result = PDFExtractionResult("example", "1", (PDFPage(1, "content"),), ("Limited coverage",))
        with patch("loghawk.api.services.pdf_extraction.get_pdf_engine") as factory:
            factory.return_value.extract.return_value = result
            warning, text = parser.parse_evidence(BytesIO(b"fixture"), "pdf")
            self.assertEqual(warning.fields["warning"], "Limited coverage")
            self.assertEqual(text.location["engine"], "example")
            self.assertEqual(text.fields, {"text": "content"})
            with patch.object(parser, "max_bytes", return_value=60):
                with self.assertRaisesRegex(ValueError, "Decoded records"):
                    parser.parse_evidence(BytesIO(b"fixture"), "pdf")


class DocxTests(unittest.TestCase):
    def test_heading_hierarchy_paragraph_order_and_tables(self):
        def row(values, header=""):
            cells = "".join(f"<w:tc>{paragraph(value)}</w:tc>" for value in values)
            return f"<w:tr>{header}{cells}</w:tr>"

        styles = '<w:style w:styleId="Sub"><w:name w:val="heading 2"/></w:style>'
        body = (
            paragraph("Architecture", "Heading1") + "<w:p/>" + paragraph("Payment", "Sub")
            + paragraph("Details") + "<w:tbl>"
            + row(["Service", "Code"], "<w:trPr><w:tblHeader/></w:trPr>")
            + row(["payment", "503"]) + "</w:tbl>" + paragraph("After table")
            + paragraph("Summary", "Heading1")
        )
        stream = docx(body, styles)
        records = parser.parse_evidence(stream, "docx", evidence_type="document-docx")
        self.assertFalse(stream.closed)
        self.assertEqual([r.record_kind for r in records],
                         ["heading", "heading", "paragraph", "table_row", "table_row", "paragraph", "heading"])
        self.assertEqual(records[2].location, {"section": ["Architecture", "Payment"], "paragraph_number": 4})
        self.assertTrue(records[3].fields["is_header"])
        self.assertEqual(records[4].fields, {
            "columns": ["Service", "Code"], "cells": ["payment", "503"], "is_header": False,
        })
        self.assertEqual(records[4].location, {"section": ["Architecture", "Payment"],
                                               "table_number": 1, "row_number": 2})
        self.assertEqual(records[5].location["paragraph_number"], 5)
        self.assertEqual(records[-1].location["section"], ["Summary"])
        self.assertFalse(any("page_number" in r.location for r in records))

    def test_nested_tables_and_merged_cells(self):
        outer = '<w:tcPr><w:gridSpan w:val="2"/></w:tcPr>' + paragraph("before")
        nested = "<w:tbl><w:tr><w:tc>" + paragraph("inside") + "</w:tc></w:tr></w:tbl>"
        body = "<w:tbl><w:tr><w:tc>" + outer + nested + paragraph("after") + "</w:tc></w:tr></w:tbl>"
        row, child = parser.parse_evidence(docx(body), "docx")
        self.assertEqual(row.fields["column_spans"], [2])
        self.assertEqual(row.fields["cells"], ["before\nafter"])
        self.assertEqual(child.fields["cells"], ["inside"])
        self.assertEqual(child.location["table_number"], 2)
        self.assertEqual(child.location["parent_cell"], {"table_number": 1, "row_number": 1, "cell_number": 1})

    def test_strict_namespace_content_controls_and_deleted_text(self):
        body = (
            '<w:p><w:pPr><w:outlineLvl w:val="0"/></w:pPr><w:r><w:t>Top</w:t></w:r></w:p>'
            '<w:sdt><w:sdtContent><w:p><w:r><w:t>First</w:t><w:tab/><w:t>last</w:t><w:br/></w:r>'
            '<w:del><w:r><w:t>deleted</w:t></w:r></w:del>'
            '<w:hyperlink><w:r><w:t>link text</w:t></w:r></w:hyperlink></w:p></w:sdtContent></w:sdt>'
        )
        stream = docx(body, namespace="http://purl.oclc.org/ooxml/wordprocessingml/main")
        heading, text = parser.parse_evidence(stream, "docx")
        self.assertEqual(heading.fields["level"], 1)
        self.assertEqual(text.fields["text"], "First\tlast\nlink text")
        self.assertEqual(text.location["section"], ["Top"])

    def test_invalid_package_or_xml(self):
        for stream in (
            archive(empty=""),
            archive(**{"word/document.xml": "<unexpected/>"}),
            archive(**{"word/document.xml": "<!DOCTYPE doc><doc/>"}),
            docx("<w:p>"),
            docx(paragraph("text"), styles="<w:style>"),
            docx("<w:sdt>" * 70 + paragraph("text") + "</w:sdt>" * 70),
        ):
            with self.subTest(stream=stream):
                with self.assertRaisesRegex(ValueError, "DOCX"):
                    parser.parse_evidence(stream, "docx")
                self.assertFalse(stream.closed)

    def test_empty_and_compressed_documents(self):
        with self.assertRaisesRegex(ValueError, "no records"):
            parser.parse_evidence(docx("<w:p/>"), "docx")
        with patch.object(parser, "max_bytes", return_value=1000):
            with self.assertRaisesRegex(ValueError, "Decompressed DOCX"):
                parser.parse_evidence(docx(paragraph("x" * 10000)), "docx")


class DocumentContractTests(unittest.TestCase):
    def test_definition_and_type_must_match_format(self):
        for fmt, wrong in (("pdf", "docx"), ("docx", "pdf")):
            type_id = "document-" + fmt
            definition = catalog.detail(type_id, {"userid": "example", "role": "User"})["revision"]["definition"]
            self.assertEqual(definition["file_format"], fmt)
            with self.assertRaisesRegex(ValueError, "format"):
                parser.parse_evidence(BytesIO(), wrong, definition=definition)
            with self.assertRaisesRegex(ValueError, "format"):
                parser.parse_evidence(BytesIO(), wrong, evidence_type=type_id)
            with self.assertRaisesRegex(ValueError, "locations"):
                parser.parse_evidence(BytesIO(), fmt, record_path="/records")

    def test_limits_and_caller_ownership(self):
        with patch.object(parser.config, "LH_EVIDENCE_PDF_ENGINE", "pdfplumber"):
            for fmt, stream in (("pdf", pdf(_TABLE_PAGE)), ("docx", docx(paragraph("a") + paragraph("b")))):
                with self.subTest(fmt=fmt):
                    with patch.object(parser, "max_bytes", return_value=10):
                        with self.assertRaisesRegex(ValueError, "Source exceeds"):
                            parser.parse_evidence(stream, fmt)
                    with patch.object(parser.config, "LH_INVESTIGATION_MAX_RECORDS_PER_FILE", 1):
                        with self.assertRaisesRegex(ValueError, "Record count"):
                            parser.parse_evidence(stream, fmt)
                    self.assertFalse(stream.closed)


if __name__ == "__main__":
    unittest.main()
