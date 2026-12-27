# Sample alert emails

One folder per source, each holding a **sanitized** real alert email:

```
examples/emails/bayt/sample1.html
examples/emails/akhtaboot/sample1.html
examples/emails/linkedin/sample1.html
examples/emails/indeed/sample1.html
examples/emails/opensooq/sample1.html
```

Sanitize before committing: remove your name, email address, unsubscribe/tracking tokens and
any personal text. Keep the structure (HTML and links) exactly as received, because that
structure is what a parser is written against.

Until a source has a sample here, its emails go through the generic LLM extractor
(`service/app/extract.py`). To add a precise parser, see `service/app/adapters/__init__.py`.
