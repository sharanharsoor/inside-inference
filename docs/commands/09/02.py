for choice in data.get("choices", []):
    if choice.get("weight_versions") is None:
        choice.pop("weight_versions", None)
