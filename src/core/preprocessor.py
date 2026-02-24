"""
NLP Preprocessing Pipeline
==========================
Handles text preprocessing including tokenization, lemmatization,
POS tagging, named entity recognition, and text normalization.

Supports spaCy and NLTK backends for flexible processing.
"""

import re
import string
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple

import numpy as np

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


@dataclass
class ProcessedText:
    """Container for preprocessed text data."""
    original_text: str
    cleaned_text: str
    tokens: List[str]
    lemmas: List[str]
    pos_tags: List[Tuple[str, str]]
    sentences: List[str]
    entities: List[Dict[str, str]]
    word_count: int
    sentence_count: int
    char_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class TextPreprocessor:
    """
    Comprehensive NLP preprocessing pipeline.
    
    Supports multiple backends (spaCy, NLTK) and provides
    tokenization, lemmatization, POS tagging, NER, and
    text normalization capabilities.
    
    Example:
        >>> preprocessor = TextPreprocessor()
        >>> result = preprocessor.process("Women are better caregivers.")
        >>> print(result.tokens)
        ['women', 'are', 'better', 'caregivers']
    """

    def __init__(self, backend: str = "spacy", language: str = "en"):
        """
        Initialize the preprocessor.
        
        Args:
            backend: NLP backend to use ('spacy' or 'nltk')
            language: Language code (default: 'en')
        """
        self.backend = backend
        self.language = language
        self._nlp = None
        self._lemmatizer = None
        self._stop_words = set()
        self._initialize_backend()

    def _initialize_backend(self):
        """Load NLP models based on selected backend."""
        if self.backend == "spacy" and SPACY_AVAILABLE:
            try:
                self._nlp = spacy.load("en_core_web_sm")
            except OSError:
                # Fallback: download model
                import subprocess
                subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
                self._nlp = spacy.load("en_core_web_sm")
        elif self.backend == "nltk" or not SPACY_AVAILABLE:
            self.backend = "nltk"
            if NLTK_AVAILABLE:
                # Download required NLTK data
                for resource in ["punkt", "averaged_perceptron_tagger",
                                 "wordnet", "stopwords", "punkt_tab",
                                 "averaged_perceptron_tagger_eng"]:
                    try:
                        nltk.download(resource, quiet=True)
                    except Exception:
                        pass
                self._lemmatizer = WordNetLemmatizer()
                try:
                    self._stop_words = set(stopwords.words("english"))
                except Exception:
                    self._stop_words = set()

    def process(self, text: str, remove_stopwords: bool = False) -> ProcessedText:
        """
        Process text through the full NLP pipeline.
        
        Args:
            text: Raw input text
            remove_stopwords: Whether to remove stop words
            
        Returns:
            ProcessedText with all linguistic annotations
        """
        cleaned = self._clean_text(text)

        if self.backend == "spacy" and self._nlp:
            return self._process_spacy(text, cleaned, remove_stopwords)
        else:
            return self._process_nltk(text, cleaned, remove_stopwords)

    def _clean_text(self, text: str) -> str:
        """
        Normalize and clean input text.
        
        Steps:
            1. Normalize unicode
            2. Remove URLs
            3. Remove excessive whitespace
            4. Normalize punctuation
        """
        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", "", text)
        # Remove email addresses
        text = re.sub(r"\S+@\S+", "", text)
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        # Remove control characters
        text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
        return text

    def _process_spacy(self, original: str, cleaned: str,
                       remove_stopwords: bool) -> ProcessedText:
        """Process text using spaCy backend."""
        doc = self._nlp(cleaned)

        tokens = []
        lemmas = []
        pos_tags = []
        entities = []

        for token in doc:
            if remove_stopwords and token.is_stop:
                continue
            if not token.is_punct and not token.is_space:
                tokens.append(token.text.lower())
                lemmas.append(token.lemma_.lower())
                pos_tags.append((token.text, token.pos_))

        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            })

        sentences = [sent.text.strip() for sent in doc.sents]

        return ProcessedText(
            original_text=original,
            cleaned_text=cleaned,
            tokens=tokens,
            lemmas=lemmas,
            pos_tags=pos_tags,
            sentences=sentences,
            entities=entities,
            word_count=len(tokens),
            sentence_count=len(sentences),
            char_count=len(cleaned),
            metadata={"backend": "spacy", "model": "en_core_web_sm"},
        )

    def _process_nltk(self, original: str, cleaned: str,
                      remove_stopwords: bool) -> ProcessedText:
        """Process text using NLTK backend."""
        try:
            sentences = sent_tokenize(cleaned)
        except Exception:
            sentences = cleaned.split(".")
            sentences = [s.strip() for s in sentences if s.strip()]

        try:
            raw_tokens = word_tokenize(cleaned)
        except Exception:
            raw_tokens = cleaned.split()

        tokens = []
        lemmas = []
        pos_tags = []

        try:
            tagged = nltk.pos_tag(raw_tokens)
        except Exception:
            tagged = [(t, "NN") for t in raw_tokens]

        for word, tag in tagged:
            if word in string.punctuation:
                continue
            if remove_stopwords and word.lower() in self._stop_words:
                continue
            tokens.append(word.lower())
            if self._lemmatizer:
                lemmas.append(self._lemmatizer.lemmatize(word.lower()))
            else:
                lemmas.append(word.lower())
            pos_tags.append((word, tag))

        return ProcessedText(
            original_text=original,
            cleaned_text=cleaned,
            tokens=tokens,
            lemmas=lemmas,
            pos_tags=pos_tags,
            sentences=sentences,
            entities=[],  # NLTK NER requires additional setup
            word_count=len(tokens),
            sentence_count=len(sentences),
            char_count=len(cleaned),
            metadata={"backend": "nltk"},
        )

    def extract_gendered_terms(self, processed: ProcessedText) -> Dict[str, List[str]]:
        """
        Extract gendered terms from processed text.
        
        Returns:
            Dictionary with 'male', 'female', and 'neutral' term lists
        """
        male_terms = {
            "he", "him", "his", "himself", "man", "men", "boy", "boys",
            "father", "son", "brother", "husband", "uncle", "grandfather",
            "king", "prince", "sir", "mr", "gentleman", "male",
            "businessman", "chairman", "spokesman", "policeman", "fireman",
        }
        female_terms = {
            "she", "her", "hers", "herself", "woman", "women", "girl", "girls",
            "mother", "daughter", "sister", "wife", "aunt", "grandmother",
            "queen", "princess", "madam", "mrs", "ms", "lady", "female",
            "businesswoman", "chairwoman", "spokeswoman", "policewoman",
        }

        result = {"male": [], "female": [], "neutral": []}
        for token in processed.tokens:
            if token in male_terms:
                result["male"].append(token)
            elif token in female_terms:
                result["female"].append(token)

        return result

    def extract_age_terms(self, processed: ProcessedText) -> Dict[str, List[str]]:
        """Extract age-related terms from processed text."""
        young_terms = {
            "young", "youth", "teenager", "teen", "adolescent", "millennial",
            "gen-z", "kid", "child", "juvenile", "minor", "youngster",
            "baby", "infant", "toddler", "boy", "girl",
        }
        elderly_terms = {
            "old", "elderly", "senior", "aged", "ancient", "geriatric",
            "retired", "boomer", "grandfather", "grandmother", "grandpa",
            "grandma", "elder", "veteran", "mature",
        }

        result = {"young": [], "elderly": [], "neutral": []}
        for token in processed.tokens:
            if token in young_terms:
                result["young"].append(token)
            elif token in elderly_terms:
                result["elderly"].append(token)

        return result

    def batch_process(self, texts: List[str],
                      remove_stopwords: bool = False) -> List[ProcessedText]:
        """Process multiple texts in batch."""
        return [self.process(text, remove_stopwords) for text in texts]
