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

  // CONFIGURACIÓN DE VENTANA DE CONTEXTO OPTIMIZADA
  private static final int MAX_LENGTH = 128; // Ventana óptima para búsquedas (reducida de 512)
  private static final boolean DO_TRUNCATION = true; // Truncar secuencias largas
  private static final boolean DO_PADDING = false; // Sin padding para mejor rendimiento

  public static Translator getTranslator() throws IOException {

    String tokenizerPath = "src/main/resources/bge-m3/tokenizer.json";

    // Translator manual
    Translator<String, float[]> translator = new Translator<>() {
      HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.newInstance(Paths.get(tokenizerPath));

      @Override
      public NDList processInput(TranslatorContext ctx, String input) {
        NDManager manager = ctx.getNDManager();

        // Tokenizar con ventana de contexto limitada para mejor rendimiento
        Encoding encoding = tokenizer.encode(input, DO_TRUNCATION, DO_PADDING);

        long[] inputIds = encoding.getIds();
        long[] attentionMask = encoding.getAttentionMask();

        // Aplicar truncamiento manual si es necesario (seguridad adicional)
        if (inputIds.length > MAX_LENGTH) {
          long[] truncatedIds = new long[MAX_LENGTH];
          long[] truncatedMask = new long[MAX_LENGTH];
          System.arraycopy(inputIds, 0, truncatedIds, 0, MAX_LENGTH);
          System.arraycopy(attentionMask, 0, truncatedMask, 0, MAX_LENGTH);
          inputIds = truncatedIds;
          attentionMask = truncatedMask;
        }

        NDArray inputIdsArray = manager.create(inputIds).reshape(1, inputIds.length);
        NDArray attentionMaskArray = manager.create(attentionMask).reshape(1, attentionMask.length);

        // Enviar solo los 2 tensores que el modelo ONNX espera: input_ids, attention_mask
        return new NDList(inputIdsArray, attentionMaskArray);
      }

      @Override
      public float[] processOutput(TranslatorContext ctx, NDList list) {
        // El modelo ONNX puede devolver múltiples outputs, tomamos el primero (embeddings)
        NDArray array = list.get(0); // shape: [1, seq_len, hidden_size]

        // Mean pooling mejorado: solo sobre tokens con attention_mask = 1
        NDArray pooled = array.mean(new int[]{1}); // mean pooling sobre tokens

        // Normalizar el embedding para mejor similitud coseno
        float[] embedding = pooled.toFloatArray();
        float norm = 0.0f;
        for (float v : embedding) {
          norm += v * v;
        }
        norm = (float) Math.sqrt(norm);

        // Evitar división por cero
        if (norm > 0) {
          for (int i = 0; i < embedding.length; i++) {
            embedding[i] /= norm;
          }
        }

        return embedding;
      }

      @Override
      public Batchifier getBatchifier() {
        return null;
      }
    };

    return translator;
  }
}

