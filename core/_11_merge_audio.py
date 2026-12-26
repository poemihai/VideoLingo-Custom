import os
import pandas as pd
from pydub import AudioSegment
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.console import Console
from core.utils import *
from core.utils.models import *
from core.utils.task_literals import parse_task_literal
console = Console()

DUB_VOCAL_FILE = 'output/dub.mp3'

DUB_SUB_FILE = 'output/dub.srt'
DUB_SRC_SUB_FILE = 'output/dub_src.srt'
OUTPUT_FILE_TEMPLATE = f"{_AUDIO_SEGS_DIR}/{{}}.wav"

def load_and_flatten_data(excel_file):
    """Load and flatten Excel data"""
    df = pd.read_excel(excel_file)
    lines = [parse_task_literal(line) for line in df['lines'].tolist()]
    lines = [item for sublist in lines for item in sublist]
    
    new_sub_times = [parse_task_literal(time) for time in df['new_sub_times'].tolist()]
    new_sub_times = [item for sublist in new_sub_times for item in sublist]
    
    return df, lines, new_sub_times

def get_audio_files(df):
    """Generate a list of audio file paths"""
    audios = []
    for index, row in df.iterrows():
        number = row['number']
        line_count = len(parse_task_literal(row['lines']))
        for line_index in range(line_index_range := line_count):
            temp_file = OUTPUT_FILE_TEMPLATE.format(f"{number}_{line_index}")
            audios.append(temp_file)
    return audios

def process_audio_segment(audio_file, sample_rate=16000):
    """Auto-detect WAV or MP3 format and normalize to 16kHz mono 16-bit PCM"""
    try:
        seg = AudioSegment.from_file(audio_file)
    except Exception as e:
        console.print(f"[bold yellow]⚠️  Skipping corrupted clip {audio_file}: {e}[/bold yellow]")
        return None
    if seg.frame_rate != sample_rate:
        seg = seg.set_frame_rate(sample_rate)
    if seg.channels != 1:
        seg = seg.set_channels(1)
    if seg.sample_width != 2:
        seg = seg.set_sample_width(2)
    return seg

def merge_audio_segments(audios, new_sub_times, sample_rate):
    raw_chunks = []
    bytes_per_sec = sample_rate * 2  # 16kHz * 2 bytes (16-bit mono) = 32,000 bytes/sec
    current_byte_pos = 0
    
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), BarColumn(), TaskProgressColumn()) as progress:
        merge_task = progress.add_task("🎵 Merging audio segments...", total=len(audios))
        
        for i, (audio_file, time_range) in enumerate(zip(audios, new_sub_times)):
            check_cancel()
            if not os.path.exists(audio_file) or os.path.getsize(audio_file) <= 44:
                progress.advance(merge_task)
                continue
                
            audio_segment = process_audio_segment(audio_file, sample_rate)
            if audio_segment is None:
                progress.advance(merge_task)
                continue
            start_time, end_time = time_range
            
            # 1. Anchor to exact start_time
            target_start_byte = int(round(start_time * bytes_per_sec))
            target_start_byte -= target_start_byte % 2
            
            silence_bytes = target_start_byte - current_byte_pos
            if silence_bytes > 0:
                raw_chunks.append(b'\x00' * silence_bytes)
                current_byte_pos += silence_bytes
            
            # 2. Prevent segment from spilling past end_time into the next subtitle
            max_end_byte = int(round((end_time + 0.3) * bytes_per_sec))
            max_end_byte -= max_end_byte % 2
            max_allowed_bytes = max(0, max_end_byte - current_byte_pos)
            
            seg_bytes = audio_segment.raw_data
            if len(seg_bytes) > max_allowed_bytes:
                seg_bytes = seg_bytes[:max_allowed_bytes]
                
            raw_chunks.append(seg_bytes)
            current_byte_pos += len(seg_bytes)
            progress.advance(merge_task)
    
    return AudioSegment(
        data=b''.join(raw_chunks),
        sample_width=2,
        frame_rate=sample_rate,
        channels=1
    )

def write_srt(path, times, lines):
    with open(path, 'w', encoding='utf-8') as f:
        for i, ((start_time, end_time), line) in enumerate(zip(times, lines), 1):
            start_str = f"{int(start_time//3600):02d}:{int((start_time%3600)//60):02d}:{int(start_time%60):02d},{int((start_time*1000)%1000):03d}"
            end_str = f"{int(end_time//3600):02d}:{int((end_time%3600)//60):02d}:{int(end_time%60):02d},{int((end_time*1000)%1000):03d}"
            
            f.write(f"{i}\n")
            f.write(f"{start_str} --> {end_str}\n")
            f.write(f"{line}\n\n")
    rprint(f"[bold green]✅ Subtitle file created: {path}[/bold green]")

def create_srt_subtitle():
    df, lines, new_sub_times = load_and_flatten_data(_8_1_AUDIO_TASK)
    write_srt(DUB_SUB_FILE, new_sub_times, lines)

    # The source lines on the timeline of the dub, for bilingual subtitles in the dubbed video
    if os.path.exists(DUB_SRC_SUB_FILE):
        os.remove(DUB_SRC_SUB_FILE)
    if 'src_lines' in df.columns:
        try:
            src_lines = [line for row in df['src_lines'].tolist() for line in parse_task_literal(row)]
        except (TypeError, ValueError, SyntaxError):
            src_lines = []
        if len(src_lines) == len(lines):
            write_srt(DUB_SRC_SUB_FILE, new_sub_times, src_lines)

def merge_full_audio():
    """Main function: Process the complete audio merging process"""
    console.print("\n[bold cyan]🎬 Starting audio merging process...[/bold cyan]")
    
    with console.status("[bold cyan]📊 Loading data from Excel...[/bold cyan]"):
        df, lines, new_sub_times = load_and_flatten_data(_8_1_AUDIO_TASK)
    console.print("[bold green]✅ Data loaded successfully[/bold green]")
    
    with console.status("[bold cyan]🔍 Getting audio file list...[/bold cyan]"):
        audios = get_audio_files(df)
    console.print(f"[bold green]✅ Found {len(audios)} audio segments[/bold green]")
    
    with console.status("[bold cyan]📝 Generating subtitle file...[/bold cyan]"):
        create_srt_subtitle()
    
    if not os.path.exists(audios[0]):
        console.print(f"[bold red]❌ Error: First audio file {audios[0]} does not exist![/bold red]")
        return
    
    sample_rate = 16000
    console.print(f"[bold green]✅ Sample rate: {sample_rate}Hz[/bold green]")

    console.print("[bold cyan]🔄 Starting audio merge process...[/bold cyan]")
    merged_audio = merge_audio_segments(audios, new_sub_times, sample_rate)
    
    with console.status("[bold cyan]💾 Exporting final audio file...[/bold cyan]"):
        merged_audio.export(DUB_VOCAL_FILE, format="mp3", parameters=["-b:a", "64k"])
    console.print(f"[bold green]✅ Audio file successfully merged![/bold green]")
    console.print(f"[bold green]📁 Output file: {DUB_VOCAL_FILE}[/bold green]")

if __name__ == "__main__":
    merge_full_audio()
