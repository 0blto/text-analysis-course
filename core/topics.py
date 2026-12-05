from itertools import product

import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel


def prepare_corpus(documents, *, no_below=10, no_above=0.4):
    dictionary = Dictionary(documents)
    dictionary.filter_extremes(no_below=no_below, no_above=no_above)

    texts = []
    for words in documents:
        filtered = [word for word in words if word in dictionary.token2id]
        if filtered:
            texts.append(filtered)

    if not texts:
        raise ValueError("После частотной фильтрации корпус LDA пуст.")

    return texts, dictionary, [dictionary.doc2bow(words) for words in texts]


def run_grid(texts, dictionary, corpus, topic_counts, random_states):
    models = {}
    topics_by_model = []
    for k, state in product(topic_counts, random_states):
        model = LdaModel(
            corpus=corpus, id2word=dictionary, num_topics=k,
            random_state=state, passes=8, iterations=30,
        )
        models[k, state] = model
        topics_by_model.append([
            [word for word, _ in model.show_topic(topic_id, topn=10)]
            for topic_id in range(k)
        ])

    coherence = CoherenceModel.for_topics(
        topics_by_model, texts=texts, dictionary=dictionary,
        coherence="c_v", topn=10, processes=1,
    )
    rows = []
    for (k, state), topics in zip(models, topics_by_model, strict=True):
        coherence.topics = topics
        rows.append({"k": k, "random_state": state, "c_v": coherence.get_coherence()})

    return pd.DataFrame(rows), models
