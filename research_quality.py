import re

def citation_audit(answer, refs):
    ids = set()
    for match in re.finditer(r'\[(\d+(?:\s*,\s*\d+)*)\]', answer):
        ids.update(int(x) for x in match.group(1).split(','))
    invalid = sorted(i for i in ids if not 1 <= i <= len(refs))
    metadata = sorted(i for i in ids if 1 <= i <= len(refs) and not refs[i-1].get('excerpt','').strip())
    return {'cited_ids': sorted(ids), 'invalid_ids': invalid, 'metadata_only_ids': metadata, 'source_count': len(refs), 'note': 'Numbered citation syntax check only; does not establish claim support or factual accuracy.'}
