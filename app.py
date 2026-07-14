from pathlib import Path

from faster_whisper import WhisperModel
from transformers import pipeline


def transcrever_audio(caminho_audio: str) -> str:
    arquivo = Path(caminho_audio)

    if not arquivo.exists():
        raise FileNotFoundError(f"Áudio não encontrado: {arquivo}")

    print("Carregando modelo de reconhecimento de voz...")

    modelo = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

    segmentos, informacoes = modelo.transcribe(
        str(arquivo),
        language="pt"
    )

    texto = " ".join(segmento.text.strip() for segmento in segmentos)

    print(f"Idioma detectado: {informacoes.language}")

    return texto


def analisar_sentimento(texto: str) -> dict:
    print("Carregando modelo de análise de sentimento...")

    analisador = pipeline(
        task="sentiment-analysis",
        model="cardiffnlp/twitter-xlm-roberta-base-sentiment"
    )

    resultado = analisador(texto)[0]

    traducao = {
        "negative": "NEGATIVO",
        "neutral": "NEUTRO",
        "positive": "POSITIVO",
    }

    classificacao = traducao.get(
        resultado["label"].lower(),
        resultado["label"]
    )

    return {
        "sentimento": classificacao,
        "confianca": round(resultado["score"] * 100, 2)
    }


def main() -> None:
    caminho_audio = input(
        "Digite o caminho do áudio, exemplo audio/teste.wav: "
    ).strip()

    try:
        texto = transcrever_audio(caminho_audio)

        if not texto:
            print("Nenhum texto foi identificado no áudio.")
            return

        print("\n===== TRANSCRIÇÃO =====")
        print(texto)

        resultado = analisar_sentimento(texto)

        print("\n===== ANÁLISE DE SENTIMENTO =====")
        print(f"Sentimento: {resultado['sentimento']}")
        print(f"Confiança: {resultado['confianca']}%")

    except FileNotFoundError as erro:
        print(erro)
    except Exception as erro:
        print(f"Erro durante o processamento: {erro}")


if __name__ == "__main__":
    main()
