engine := protocolcodec.NewBuiltinEngine()
res, err := engine.TranslateResponse(
    llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, []byte(body), nil,
)
