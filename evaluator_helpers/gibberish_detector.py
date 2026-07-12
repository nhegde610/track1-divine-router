import re
import base64
import binascii
import unicodedata

_BASE64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")

def sanitize_unprintable(text: str) -> str:
    """
    Replace non-printable control characters (except newline, carriage return, and tab)
    and the unicode replacement character \ufffd with a space character.
    """
    if not text:
        return text
    
    chars = []
    for c in text:
        if c == '\ufffd':
            chars.append(' ')
        elif c in ('\n', '\r', '\t'):
            chars.append(c)
        else:
            # Check unicode category: 'Cc' is control, 'Cf' is format, etc.
            category = unicodedata.category(c)
            if category.startswith('C') or ord(c) < 32:
                chars.append(' ')
            else:
                chars.append(c)
                
    return "".join(chars)

def is_base64_token(word: str) -> bool:
    """
    Verify if a token (minimum length 4) is a valid base64 encoded string.
    """
    if len(word) < 4:
        return False
    if not _BASE64_RE.match(word):
        return False
    
    # Exclude purely lowercase/uppercase alphabetic strings of length >= 50,
    # as these are statistically consonant gibberish, not real base64.
    if len(word) >= 50:
        if word.isalpha() and (word.islower() or word.isupper()):
            return False
            
    # Pad string if necessary for base64 library validation
    missing_padding = len(word) % 4
    padded_word = word
    if missing_padding:
        padded_word += '=' * (4 - missing_padding)
        
    try:
        base64.b64decode(padded_word, validate=True)
        return True
    except binascii.Error:
        return False
    except Exception:
        return False

def is_gibberish(text: str) -> bool:
    """
    Heuristically checks if the given text is gibberish or a repetition loop.
    Returns True if gibberish, False otherwise.
    """
    if not text or not text.strip():
        return False

    # 1. Consecutive Character Repetition Check (more than 8 identical characters in a row)
    # Ignore spaces, newlines, tabs, and standard formatting lines (e.g. ------ or =====)
    ignored_repeats = {' ', '\n', '\r', '\t', '-', '=', '_', '*', '#', '/'}
    consec_count = 0
    last_char = None
    for char in text:
        if char == last_char:
            if char not in ignored_repeats:
                consec_count += 1
                if consec_count > 8:  # 9 consecutive identical characters
                    return True
        else:
            last_char = char
            consec_count = 1

    # Get lowercased words for loop and vowel checks
    words = [w.strip() for w in text.split() if w.strip()]
    lower_words = [w.lower() for w in words]

    # 2. Consecutive Word/Token Repetition Check
    # Check for 1-word loops (word repeated 5+ times consecutively)
    if len(lower_words) >= 5:
        for i in range(len(lower_words) - 4):
            if len(set(lower_words[i:i+5])) == 1:
                return True
                
    # Check for 2-word phrase loops (phrase repeated 4+ times consecutively)
    if len(lower_words) >= 8:
        for i in range(len(lower_words) - 7):
            if lower_words[i:i+2] == lower_words[i+2:i+4] == lower_words[i+4:i+6] == lower_words[i+6:i+8]:
                return True
                
    # Check for 3-word phrase loops (phrase repeated 4+ times consecutively)
    if len(lower_words) >= 12:
        for i in range(len(lower_words) - 11):
            if lower_words[i:i+3] == lower_words[i+3:i+6] == lower_words[i+6:i+9] == lower_words[i+9:i+12]:
                return True

    # 3. Vowel-less Long Words Check (length >= 50, 0 vowels, not base64)
    vowels = {'a', 'e', 'i', 'o', 'u', 'y'}
    for word in words:
        # Clean word to check purely alphabetic vowel counts
        clean_word = "".join(c for c in word if c.isalpha())
        if len(clean_word) >= 50:
            word_lower = clean_word.lower()
            # If there are no vowels in this long word
            if not any(v in word_lower for v in vowels):
                # Ensure it is not a valid base64 token
                if not is_base64_token(word):
                    return True

    # 4. Alphanumeric Ratio Check
    # If the text is >= 15 characters, but contains less than 8% alphanumeric characters
    if len(text) >= 15:
        alnum_count = sum(1 for c in text if c.isalnum())
        if alnum_count / len(text) < 0.08:
            return True

    return False
