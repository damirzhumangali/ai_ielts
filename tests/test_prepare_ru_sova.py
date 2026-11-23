import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.prepare_ru_sova import entries


class SovaRangeTests(unittest.TestCase):
    def test_reads_complete_pairs_between_two_partial_tar_members(self):
        first = "55555555-0000-0000-0000-000000000001"
        second = "55555555-0000-0000-0000-000000000002"
        partial = io.BytesIO()
        with tarfile.open(fileobj=partial, mode="w") as archive:
            for ident in (first, second, first):
                if partial.tell() and ident == first:
                    end = partial.tell() + 180
                for suffix, contents in (("wav", b"audio" * 4000),
                                         ("json", json.dumps({"id": ident, "text": "кто здесь"}).encode())):
                    member = tarfile.TarInfo(ident + "." + suffix)
                    member.size = len(contents)
                    archive.addfile(member, io.BytesIO(contents))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "range.tar"
            path.write_bytes(partial.getvalue()[1024:end])
            self.assertEqual(list(entries(path)), [(second, b"audio" * 4000, "кто здесь")])
