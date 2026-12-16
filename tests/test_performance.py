import tempfile, unittest, subprocess, json
from pathlib import Path
from unittest.mock import patch, Mock
from types import SimpleNamespace
from app import hardware, transcriber, editor
from app.models import ClipCandidate, RenderSettings
from app.config import get_ffmpeg_exe

class PerformanceTests(unittest.TestCase):
    def test_actual_probe_rejects_advertised_but_broken_gpu(self):
        hardware.benchmark.cache_clear()
        try:
            def fake(cmd,**kwargs):
                return subprocess.CompletedProcess(cmd, 1 if 'h264_nvenc' in cmd else 0,'','missing DLL' if 'h264_nvenc' in cmd else '')
            with patch.object(hardware.subprocess,'run',side_effect=fake) as run:
                result=hardware.available_encoders('test-ffmpeg')
                self.assertFalse(result['h264_nvenc']['ok'])
                self.assertTrue(result['h264_qsv']['ok'])
                self.assertNotIn('h264_nvenc',hardware.encoder_order('test-ffmpeg','nvidia'))
                self.assertEqual(run.call_count,3)
        finally: hardware.benchmark.cache_clear()
    def test_failed_encoder_is_not_retried(self):
        with patch.object(hardware,'_FAILED',set()),patch.object(hardware,'benchmark',return_value={'h264_nvenc':{'ok':True,'speed':8},'libx264':{'ok':True,'speed':4}}):
            self.assertEqual(hardware.encoder_order('test','auto')[0],'h264_nvenc')
            hardware.mark_failed('h264_nvenc')
            self.assertEqual(hardware.encoder_order('test','auto'),['libx264'])
    def test_persistent_transcript_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'media';p.write_bytes(b'test')
            model=Mock();model.transcribe.return_value=([SimpleNamespace(text='hello',words=[SimpleNamespace(word='hello',start=.1,end=.5)])],None)
            with patch.object(transcriber,'DATA_DIR',Path(d)),patch.object(transcriber,'_extract_wav_slice'),patch.object(transcriber,'_get_whisper_model',return_value=(model,'cpu')):
                first=transcriber.transcribe_clip_range(p,2,3,'large-v3-turbo');second=transcriber.transcribe_clip_range(p,2,3,'large-v3-turbo')
                self.assertEqual(first,second);self.assertEqual(model.transcribe.call_count,1);self.assertEqual(first[1][0].start,2.1)
                transcriber.transcribe_clip_range(p,2,3,'hinglish-apex');self.assertEqual(model.transcribe.call_count,2)
    def test_fast_720p_all_layouts_and_stage_reporting(self):
        with tempfile.TemporaryDirectory() as d,patch.object(editor,'EXPORTS_DIR',Path(d)/'exports'):
            p=Path(d)/'video.mp4';subprocess.run([get_ffmpeg_exe(),'-v','error','-y','-f','lavfi','-i','testsrc2=size=640x360:rate=24:duration=3','-c:v','libx264',str(p)],check=True,timeout=30)
            c=ClipCandidate(id='clip_1',index=1,start=.5,end=2.5,duration=2,score=55,hook_text='Test')
            stages=[]
            for layout in ('smart_crop','blur_bg','split_cam'):
                settings=RenderSettings(layout=layout,resolution=720,performance='fast',encoder='cpu',face_tracking='off',filter_preset='none',normalize_audio=False)
                with patch.object(editor,'_face_samples',side_effect=AssertionError('Off should skip detection')):
                    out=editor.render_short_clip(p,'test',c,settings,stage_cb=lambda stage,**kw:stages.append((stage,kw)))
                meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','json',str(out)]))
                self.assertEqual((meta['streams'][0]['width'],meta['streams'][0]['height']),(720,1280))
            self.assertTrue(any(s=='Encoding' and k.get('encoder')=='libx264' for s,k in stages))
    def test_sample_face_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'video.mp4';subprocess.run([get_ffmpeg_exe(),'-v','error','-y','-f','lavfi','-i','testsrc2=size=640x360:rate=24:duration=3','-c:v','libx264',str(p)],check=True,timeout=30)
            editor._sample_faces.cache_clear()
            first=editor._face_samples(p,0,3,640,360,6);second=editor._face_samples(p,0,3,640,360,6)
            self.assertEqual(len(first),6);self.assertEqual(first,second);self.assertEqual(editor._sample_faces.cache_info().hits,1)
