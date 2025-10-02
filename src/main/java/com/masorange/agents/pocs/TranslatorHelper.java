package com.masorange.agents.pocs;

import ai.djl.huggingface.tokenizers.Encoding;
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.translate.Batchifier;
import ai.djl.translate.Translator;
import ai.djl.translate.TranslatorContext;
import java.io.IOException;
import java.nio.file.Paths;

public class TranslatorHelper {

  public static Translator getTranslator() throws IOException {

    String tokenizerPath = "src/main/resources/onnx_model/tokenizer.json";

    // Translator manual
    Translator<String, float[]> translator = new Translator<>() {
      HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.newInstance(Paths.get(tokenizerPath));

      @Override
      public NDList processInput(TranslatorContext ctx, String input) {
        NDManager manager = ctx.getNDManager();

        Encoding encoding = tokenizer.encode(input);

        long[] inputIds = encoding.getIds();
        long[] attentionMask = encoding.getAttentionMask();
        long[] tokenTypeIds = encoding.getTypeIds();

        NDArray inputIdsArray = manager.create(inputIds).reshape(1, inputIds.length);
        NDArray attentionMaskArray = manager.create(attentionMask).reshape(1, attentionMask.length);
        NDArray tokenTypeIdsArray = manager.create(tokenTypeIds).reshape(1, tokenTypeIds.length);

        return new NDList(inputIdsArray, attentionMaskArray, tokenTypeIdsArray);
      }

      @Override
      public float[] processOutput(TranslatorContext ctx, NDList list) {
        NDArray array = list.singletonOrThrow(); // shape: [1, seq_len, hidden_size]
        NDArray pooled = array.mean(new int[]{1}); // mean pooling sobre tokens
        return pooled.toFloatArray();


      }

      @Override
      public Batchifier getBatchifier() {
        return null;
      }
    };

    return translator;
  }
}
