import math
from collections import Counter, defaultdict


class TrigramLM:
    def __init__(self, vocab):
        self.vocab = set(vocab) - {"<s>"}
        self.V = len(self.vocab)
        self.trigrams = Counter()
        self.contexts = Counter()
        self.successors = defaultdict(Counter)

    def _pad(self, doc):
        return ["<s>", "<s>"] + [t for t in doc if t != "<s>"]

    def fit(self, docs):
        for doc in docs:
            tokens = self._pad(doc)
            for a, b, w in zip(tokens, tokens[1:], tokens[2:]):
                self.trigrams[(a, b, w)] += 1
                self.contexts[(a, b)] += 1
                self.successors[(a, b)][w] += 1
        return self

    def prob(self, context, word, k=0):
        a, b = context
        numerator = self.trigrams[(a, b, word)] + k
        denominator = self.contexts[(a, b)] + k * self.V
        return numerator / denominator if denominator else 0.0

    def log_likelihood(self, docs, k=0):
        logp, n_tokens, zeros = 0.0, 0, 0
        for doc in docs:
            tokens = self._pad(doc)
            for a, b, w in zip(tokens, tokens[1:], tokens[2:]):
                p = self.prob((a, b), w, k=k)
                n_tokens += 1
                if p == 0:
                    zeros += 1
                else:
                    logp += math.log(p)
        return (-math.inf if zeros else logp), n_tokens, zeros

    def perplexity(self, docs, k=0):
        logp, n_tokens, _ = self.log_likelihood(docs, k=k)
        return math.exp(-logp / n_tokens)

    def generate(self, rng, max_len=30):
        context = ("<s>", "<s>")
        result = ["<s>"]
        for _ in range(max_len):
            continuations = self.successors.get(context)
            if not continuations:
                break
            words, counts = zip(*continuations.items())
            word = rng.choices(words, weights=counts, k=1)[0]
            result.append(word)
            if word == "</s>":
                break
            context = (context[1], word)
        return " ".join(result)
