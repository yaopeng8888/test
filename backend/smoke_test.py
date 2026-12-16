"""Smoke test for Voice Studio backend (mock engine)."""
import json
import urllib.request
import wave
import io

BASE = "http://127.0.0.1:8765"


def post(path, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.read()


def main():
    print("health:", json.loads(get("/api/health").decode("utf-8")))

    parsed = post("/api/parse", {"script": "小乐（whisper）：你还没睡啊。\n旁白：窗外下着小雨。\n[breath] 晚安。"})
    print("parse:", json.dumps(parsed, ensure_ascii=False))

    clips = []
    cursor = 0.0
    for c in parsed["clips"]:
        r = post("/api/tts", {"text": c["text"], "voice": "narrator", "mode": c["mode"]})
        print("tts:", json.dumps(r, ensure_ascii=False))
        clips.append(
            {
                "id": c["role"] + str(cursor),
                "audio_id": r["id"],
                "start": cursor,
                "pan": 0.2,
                "gain": 1.0,
                "distance": 0.5,
            }
        )
        cursor += r["duration"] + 0.2

    mix = post("/api/export", {"clips": clips, "duration": cursor})
    print("export:", json.dumps(mix, ensure_ascii=False))
    wav_bytes = get(mix["url"])
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        print(
            "mix wav:",
            "channels=", w.getnchannels(),
            "rate=", w.getframerate(),
            "frames=", w.getnframes(),
            "seconds=", round(w.getnframes() / w.getframerate(), 2),
        )
    print("SMOKE OK")


if __name__ == "__main__":
    main()
