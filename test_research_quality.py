import unittest
from research_quality import citation_audit
class CitationTests(unittest.TestCase):
    def test_invalid_and_metadata(self):
        a=citation_audit('Claims [1, 2] and [9].',[{'excerpt':'text'},{'excerpt':''}])
        self.assertEqual(a['invalid_ids'],[9]); self.assertEqual(a['metadata_only_ids'],[2])
    def test_no_citations(self):
        self.assertEqual(citation_audit('No references',[])['cited_ids'],[])
