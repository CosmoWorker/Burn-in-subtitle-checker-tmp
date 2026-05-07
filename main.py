import os
import cv2
import json
from groq import Groq
from rapidocr_onnxruntime import RapidOCR
from rapidfuzz import fuzz

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
ocr_engine = RapidOCR()

def get_whisper_segments(video_path): # a groq whisper model for STT
    with open(video_path, "rb") as file:
        transcription = groq_client.audio.transcriptions.create(
            file=(video_path, file.read()),
            model="whisper-large-v3-turbo",
            response_format="verbose_json",
        )
    return json.loads(transcription.model_dump_json()).get("segments", [])

def get_midpoint_frame_text(video_path, start_time, end_time):
    mid_time = start_time + (end_time - start_time) / 2 # calculating mid time to get subtitles in that time frame
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, mid_time * 1000)
    ret, frame = cap.read()
    cap.release()
    
    if not ret: return ""
        
    h, w, _ = frame.shape
    crop_h = int(h * 0.85)
    cropped_frame = frame[crop_h:h, 0:w]
    result, _ = ocr_engine(cropped_frame)
    
    if not result: return ""
        
    return " ".join([item[1] for item in result])

def generate_html_report(results, output_file="report.html"):
    html = """
    <html><head><style>
        body { font-family: sans-serif; padding: 20px; }
        table { border-collapse: collapse; width: 100%; }
        th, td { padding: 12px; border: 1px solid #ddd; text-align: left; }
        th { background-color: #f4f4f4; }
    </style></head><body>
    <h2>Audio-Subtitle Mismatch Report</h2>
    <table>
        <tr><th>Timestamp</th><th>Audio Text (Whisper)</th><th>Subtitle Text (OCR)</th><th>Match Score</th></tr>
    """
    
    for r in results:
        html += f"""
        <tr>
            <td>{r['start']:.1f}s - {r['end']:.1f}s</td>
            <td>{r['audio_text']}</td>
            <td>{r['ocr_text']}</td>
            <td>{r['score']:.1f}%</td>
        </tr>"""
        
    html += "</table></body></html>"
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nReport generated: {output_file}")

def main(video_path):
    segments = get_whisper_segments(video_path)
    results = []
    
    for seg in segments:
        audio_text = seg["text"].strip()
        start, end = seg["start"], seg["end"]
        ocr_text = get_midpoint_frame_text(video_path, start, end)
        score = fuzz.token_sort_ratio(audio_text, ocr_text)
        
        results.append({
            "start": start, "end": end,
            "audio_text": audio_text, "ocr_text": ocr_text,
            "score": score
        })
        print(f"[{start:.1f}s] ASR: '{audio_text}' | OCR: '{ocr_text}' | Score: {score:.1f}")
        
    generate_html_report(results)

if __name__ == "__main__":
    main("sample_video.mp4") # a sample video path to be tested