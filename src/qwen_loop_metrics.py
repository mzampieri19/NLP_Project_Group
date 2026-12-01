"""Distinguish sustained contiguous output cycles from bag-of-n-grams flags."""
import re


def words(text):
    return re.findall(r"\w+(?:['’]\w+)?", text.casefold())


def metrics(text):
    ws = words(text)
    five = list(zip(*(ws[i:] for i in range(5))))
    # Find the largest contiguous repeated 4–32-word block, repeated at least four times.
    # Compare words so capitalization and punctuation variants still count as one cycle.
    best = None
    for width in range(4, min(32, len(ws)//4)+1):
        same = 0
        for i in range(width, len(ws)):
            same = same+1 if ws[i] == ws[i-width] else 0
            if same >= 3*width:
                start, span = i+1-same-width, same+width
                repeats = span//width
                if best is None or (span, -width) > (best['span_words'], -best['block_words']):
                    best = dict(start_word=start, end_word=i+1, span_words=span, block_words=width,
                                full_repeats=repeats, tail_words=len(ws)-i-1)
    return dict(word_count=len(ws), repeated_5gram_fraction=(len(five)-len(set(five)))/len(five) if five else 0.,
                high_5gram=(len(five)-len(set(five)))*5>=len(five) if five else False,
                contiguous_loop=bool(best), loop=best)
