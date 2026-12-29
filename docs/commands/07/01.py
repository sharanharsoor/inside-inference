def choose(draft, predictions):
    assert len(predictions) == len(draft) + 1
    for i, guess in enumerate(draft):
        if guess != predictions[i]:
            return draft[:i] + [predictions[i]], i
    return draft + [predictions[-1]], len(draft)
