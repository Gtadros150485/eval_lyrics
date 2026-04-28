import math
import pytest

from eval_lyrics.metrics import (
    wer, cer,
    hallucination_rate, coverage,
    timestamp_mae_words, timestamp_mae_lines,
)
from eval_lyrics.models import Word, Line
from eval_lyrics.normalise import normalise, tokenise
from eval_lyrics.evaluator import Evaluator
from eval_lyrics.models import LyricsDoc

def words(*pairs) -> list[Word]:
    return [Word(text=t, start=s, end=s + 0.3) for t, s in pairs]


def lines(*pairs) -> list[Line]:
    return [Line(text=t, start=s) for t, s in pairs]


def doc(track_id, lang, word_list=None, line_list=None) -> LyricsDoc:
    return LyricsDoc(
        track_id=track_id,
        language=lang,
        words=word_list or [],
        lines=line_list or [],
    )

class TestNormalise:
    def test_english_lowercase_punct(self):
        assert normalise("Hello, World!", "en") == "hello world"

    def test_french_diacritics_stripped(self):
        assert normalise("Étoile", "fr") == "etoile"

    def test_russian_no_accent_strip(self):
        # Cyrillic should pass through lowercased
        result = normalise("Привет МИР", "ru")
        assert "привет" in result and "мир" in result

    def test_japanese_keeps_cjk(self):
        result = normalise("こんにちは世界", "jp")
        assert "こんにちは" in result
        assert "世界" in result

    def test_collapse_whitespace(self):
        assert normalise("  hello   world  ", "en") == "hello world"

class TestWER:
    def test_perfect(self):
        assert wer("hello world", "hello world", "en") == 0.0

    def test_one_substitution(self):
        # 1 sub / 2 ref tokens = 0.5
        assert math.isclose(wer("hello world", "hello earth", "en"), 0.5, rel_tol=1e-3)

    def test_full_mismatch(self):
        # WER capped at 1.0
        assert wer("abc def", "xyz uvw mno", "en") <= 1.0

    def test_empty_ref(self):
        assert wer("", "", "en") == 0.0

    def test_empty_hyp(self):
        assert wer("hello world", "", "en") == 1.0

    def test_case_insensitive(self):
        assert wer("Hello World", "hello world", "en") == 0.0

    def test_french_diacritics(self):
        # "etoile" vs "étoile" should normalise to same → WER=0
        assert wer("étoile", "etoile", "fr") == 0.0

class TestCER:
    def test_perfect(self):
        assert cer("hello", "hello", "en") == 0.0

    def test_one_char_insertion(self):
        # "hello" vs "helloo" → 1 insertion / 5 chars
        result = cer("hello", "helloo", "en")
        assert math.isclose(result, 1 / 5, rel_tol=1e-3)

    def test_empty_ref(self):
        assert cer("", "", "en") == 0.0

class TestHallucinationRate:
    def test_no_hallucination(self):
        assert hallucination_rate("the cat sat", "the cat sat", "en") == 0.0

    def test_full_hallucination(self):
        result = hallucination_rate("the cat sat", "dog barked loudly", "en")
        assert result == 1.0

    def test_partial(self):
        # "the" is in ref, "alien" is not → 1/2 = 0.5
        result = hallucination_rate("the cat sat", "the alien", "en")
        assert math.isclose(result, 0.5, rel_tol=1e-3)

    def test_empty_hyp(self):
        assert hallucination_rate("the cat sat", "", "en") == 0.0


class TestCoverage:
    def test_full_coverage(self):
        assert coverage("hello world", "world hello extra", "en") == 1.0

    def test_zero_coverage(self):
        assert coverage("hello world", "foo bar baz", "en") == 0.0

    def test_half_coverage(self):
        result = coverage("hello world", "hello xyz", "en")
        assert math.isclose(result, 0.5, rel_tol=1e-3)

    def test_empty_ref(self):
        assert coverage("", "anything", "en") == 1.0


class TestTimestampMAEWords:
    def test_perfect_sync(self):
        ref = words(("hello", 1.0), ("world", 2.0))
        hyp = words(("hello", 1.0), ("world", 2.0))
        assert timestamp_mae_words(ref, hyp) == 0.0

    def test_constant_offset(self):
        ref = words(("hello", 1.0), ("world", 2.0))
        hyp = words(("hello", 1.1), ("world", 2.1))
        result = timestamp_mae_words(ref, hyp)
        assert math.isclose(result, 0.1, rel_tol=1e-3)

    def test_unmatched_words_excluded(self):
        ref = words(("hello", 1.0), ("world", 2.0))
        hyp = words(("hello", 1.5), ("alien", 99.0))   # "alien" won't match "world"
        result = timestamp_mae_words(ref, hyp)
        assert math.isclose(result, 0.5, rel_tol=1e-3)

    def test_empty_inputs(self):
        assert timestamp_mae_words([], []) is None
        assert timestamp_mae_words(words(("hi", 1.0)), []) is None



class TestTimestampMAELines:
    def test_perfect(self):
        ref = lines(("hello world", 1.0), ("foo bar", 5.0))
        hyp = lines(("hello world", 1.0), ("foo bar", 5.0))
        assert timestamp_mae_lines(ref, hyp) == 0.0

    def test_offset(self):
        ref = lines(("line one", 1.0), ("line two", 3.0))
        hyp = lines(("line one", 1.2), ("line two", 3.2))
        result = timestamp_mae_lines(ref, hyp)
        assert math.isclose(result, 0.2, rel_tol=1e-3)



class TestEvaluator:
    def _make_docs(self, lang="en"):
        ref = doc(
            "test-track", lang,
            word_list=words(("hello", 1.0), ("world", 2.0)),
        )
        hyp = doc(
            "test-track", lang,
            word_list=words(("hello", 1.05), ("world", 2.10)),
        )
        return ref, hyp

    def test_perfect_text(self):
        ref, hyp = self._make_docs()
        ev = Evaluator()
        result = ev.evaluate_track(ref, hyp)
        assert result.wer == 0.0
        assert result.cer == 0.0
        assert result.coverage == 1.0
        assert result.hallucination_rate == 0.0

    def test_timestamp_mae_computed(self):
        ref, hyp = self._make_docs()
        ev = Evaluator()
        result = ev.evaluate_track(ref, hyp)
        assert result.timestamp_mae is not None
        assert result.timestamp_mae < 0.2   # small offset

    def test_lang_override(self):
        ref = doc("t", "en", word_list=words(("bonjour", 1.0)))
        hyp = doc("t", "en", word_list=words(("bonjour", 1.0)))
        ev = Evaluator(lang_override="fr")
        result = ev.evaluate_track(ref, hyp)
        assert result.language == "fr"

    def test_aggregate_overall(self):
        ev = Evaluator()
        ref, hyp = self._make_docs()
        results = [ev.evaluate_track(ref, hyp)]
        agg = ev.aggregate(results)
        assert "overall" in agg
        assert agg["overall"]["n"] == 1
        assert agg["overall"]["wer_mean"] == 0.0

    def test_aggregate_per_language(self):
        ev = Evaluator()
        ref_en, hyp_en = self._make_docs("en")
        ref_fr, hyp_fr = self._make_docs("fr")
        results = [
            ev.evaluate_track(ref_en, hyp_en),
            ev.evaluate_track(ref_fr, hyp_fr),
        ]
        agg = ev.aggregate(results)
        assert "en" in agg["per_language"]
        assert "fr" in agg["per_language"]
