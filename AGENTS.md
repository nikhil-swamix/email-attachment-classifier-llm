# Libraries Documentation

## 1. Instructor - Structured LLM Outputs

**GitHub:** [jxnl/instructor](https://github.com/jxnl/instructor)
**Install:** `pip install -U instructor`

### Overview
Instructor is a Python library for structured outputs from LLMs, built on Pydantic. It handles validation, retries, and streaming transparently.

### Key Features
- Response Models via Pydantic
- Automatic Retry Management
- Built-in Validation
- Streaming Support (Partial/Iterable)
- Multi-provider support (OpenAI, Anthropic, Cohere, Gemini, Litellm)

### Relevance to Codebase
Currently in `classify_attachments.py:189-225`, you use manual JSON parsing:

```python
# Current approach - manual parsing
json_match = re.search(r'\{[\s\S]*\}', response_text)
result = json.loads(json_match.group(0))
```

### Migration to Instructor

#### Define Pydantic Model
```python
from pydantic import BaseModel

class AttachmentClassification(BaseModel):
    relevant: list[str]
    irrelevant: list[str]
```

#### Patch OpenRouter Client
```python
import instructor
from openai import OpenAI

client = instructor.from_openai(
    OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )
)
```

#### Replace LLM Call
```python
# Replace classify_attachments() return
def classify_attachments(html_body: str, attachment_filenames: List[str], api_key: str):
    # ... prompt building ...

    result = client.chat.completions.create(
        model=os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet"),
        messages=[{"role": "user", "content": prompt}],
        response_model=AttachmentClassification  # Auto-validated
    )

    # result is now a validated AttachmentClassification object
    return {"relevant": result.relevant, "irrelevant": result.irrelevant}
```

#### Benefits
- No manual regex/JSON parsing
- Automatic validation of response structure
- Built-in retries on validation failure
- Type-safe returns

---

## 2. mail-parser - Email Parsing

**PyPI:** [mail-parser](https://pypi.org/project/mail-parser/)
**Install:** `pip install mail-parser`

### Overview
Simpler email parsing alternative to Python's built-in `email` module.

### Relevance to Codebase
Currently in `classify_attachments.py:15-72`, you use:

```python
from email import message_from_bytes
msg = message_from_bytes(eml_bytes)
# Manual walk() through parts, regex filename extraction...
```

### Migration to mail-parser

#### Current vs mail-parser
```python
# Current approach (classify_attachments.py:15-72)
from email import message_from_bytes
msg = message_from_bytes(eml_bytes)
html_body = ""
attachments = []
for part in msg.walk():
    content_type = part.get_content_type()
    # ... 50+ lines of manual parsing ...

# mail-parser approach
from mailparser import mailparser
mail = mailparser.parse_from_file(eml_path)

html_body = mail.text_html  # Already extracted
attachments = [att['filename'] for att in mail.attachments]  # Done
```

#### mail-parser API
```python
from mailparser import mailparser

# Parse from file
mail = mailparser.parse_from_file("email.eml")

# Parse from bytes
mail = mailparser.parse_from_bytes(eml_bytes)

# Access headers
mail.subject      # Email subject
mail.from_        # From address
mail.to           # To addresses
mail.date         # Date

# Access body
mail.text_plain   # Plain text body
mail.text_html    # HTML body

# Access attachments
for att in mail.attachments:
    print(att['filename'])
    print(att['content_type'])
    print(att['payload'])  # Binary content
```

#### Benefits
- Cleaner API, less code
- Built-in filename extraction
- Automatic charset decoding
- Simplified attachment handling

#### Trade-offs
- Additional dependency (built-in `email` module works fine)
- Less control for edge cases
- May not handle all .eml variations

---

## Integration Example: Using Both

```python
import instructor
from openai import OpenAI
from mailparser import mailparser
from pydantic import BaseModel

class AttachmentClassification(BaseModel):
    relevant: list[str]
    irrelevant: list[str]

def classify_attachments_optimized(eml_path: str, api_key: str):
    # Parse email with mail-parser
    mail = mailparser.parse_from_file(eml_path)
    html_body = mail.text_html
    attachments = [att['filename'] for att in mail.attachments]

    # Filter for pattern
    attachments = [a for a in attachments if re.match(r'example_\d+_attachment_\d+\.', a)]

    # LLM classification with instructor
    client = instructor.from_openai(OpenAI(api_key=api_key))
    result = client.chat.completions.create(
        model="anthropic/claude-3.5-sonnet",
        messages=[{"role": "user", "content": f"Classify: {attachments}"}],
        response_model=AttachmentClassification
    )

    return result  # Validated Pydantic model
```

---

## References
- **Instructor GitHub:** https://github.com/jxnl/instructor
- **mail-parser PyPI:** https://pypi.org/project/mail-parser/
- **Current implementation:** `classify_attachments.py:15-72` (email parsing), `:189-225` (LLM parsing)
