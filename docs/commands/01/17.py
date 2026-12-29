messages = request["messages"]
if "Remember" in str(messages[-1]):
    answer = "Noted."
elif "ORD-42" in json.dumps(messages):
    answer = "ORD-42"
else:
    answer = "UNKNOWN"
