"""An HTTP throttle should never be retried before a requested delay."""

import unittest
from quotes import rate_delay


class DelayTest(unittest.TestCase):
    def test_numeric(self):
        self.assertEqual(rate_delay("78", 0, 0), 78)
        self.assertEqual(rate_delay("16", 1, 0), 120)
        self.assertEqual(rate_delay("1800", 1, 0), 1800)

    def test_http_epoch(self):
        self.assertEqual(rate_delay("Thu, 01 Jan 1970 00:04:00 GMT", 0, 29.5), 211)
        self.assertEqual(rate_delay("Thu, 01 Jan 1970 00:04:00 GMT", 1, 260), 120)

    def test_invalid_or_empty(self):
        for h in ["invalid", None, "", "Thu, 01 Jan 1970 00:04:00"]:
            self.assertEqual(rate_delay(h, 2, 0), 240)
