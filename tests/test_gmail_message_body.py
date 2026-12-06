import base64
import unittest

from app.gmail import _extract_text


def _encoded(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


class GmailMessageBodyTests(unittest.TestCase):
    def test_html_only_message_returns_readable_text_without_markup_or_scripts(self):
        body = _extract_text(
            {
                "mimeType": "text/html",
                "body": {"data": _encoded("<html><body><p>Hello &amp; welcome.</p><script>hidden()</script></body></html>")},
            }
        )

        self.assertEqual(body, "Hello & welcome.")

    def test_multipart_message_prefers_plain_text_over_html(self):
        body = _extract_text(
            {
                "mimeType": "multipart/alternative",
                "parts": [
                    {"mimeType": "text/plain", "body": {"data": _encoded("Plain email body.")}},
                    {"mimeType": "text/html", "body": {"data": _encoded("<p>HTML email body.</p>")}},
                ],
            }
        )

        self.assertEqual(body, "Plain email body.")


if __name__ == "__main__":
    unittest.main()
