import contextlib, io, json, os, shutil, tempfile, threading, unittest
from pathlib import Path
from unittest.mock import patch, Mock
from app import first_launch as fl, download_telemetry as dt, model_manager as mm
from app.server import STATIC_DIR
try: from playwright.sync_api import sync_playwright
except ImportError: sync_playwright=None

class Setup415Tests(unittest.TestCase):
    def test_approval_cannot_switch_component(self):
        state={'status':'missing','steps':{k:'missing' for k in fl.STEPS},'next':fl.STEPS[0]}
        with patch.object(fl,'_STATE',state),patch.object(mm,'_TASK',{'status':'done'}):
            with self.assertRaisesRegex(ValueError,'Confirm'):fl.start(True,component=fl.STEPS[1])
        with patch.object(fl,'_STATE',state),patch.object(fl,'_scan',return_value=[fl.STEPS[1]]),patch.object(mm,'_TASK',{'status':'running'}),patch.object(mm,'_download') as dl,patch.object(fl.am,'ensure_ollama') as install:
            fl._worker(True,'',fl.STEPS[0]);dl.assert_not_called();install.assert_not_called();self.assertEqual(fl.state()['next'],fl.STEPS[1])
    def test_hf_checkpoint_resume(self):
        # Model provider writes after progress.update; cancel retains previous chunk.
        import huggingface_hub as hf
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);marker=root/'pause';partial=root/'model.incomplete';final=root/'model.bin';calls=[]
            def download(*,tqdm_class=None,**kwargs):
                offset=partial.stat().st_size if partial.exists() else 0;calls.append(offset)
                with partial.open('ab') as f,tqdm_class(total=100,initial=offset) as p:
                    for n in range(offset,100,20):
                        p.update(20);f.write(b'x'*20);f.flush()
                        if len(calls)==1:marker.touch()
                partial.rename(final);return str(final)
            with patch.object(dt,'hf_manifest',return_value=('sha',[('model.bin',100,False)])),patch.object(hf,'hf_hub_download',download),patch.dict(os.environ,{'CF_CANCEL_FILE':str(marker)}),contextlib.redirect_stdout(io.StringIO()) as logs:
                with self.assertRaises(InterruptedError):dt.hf_transfer('repo')
                self.assertEqual(partial.stat().st_size,20);marker.unlink();dt.hf_transfer('repo');self.assertEqual(calls,[0,20]);self.assertEqual(final.stat().st_size,100)
                events=[json.loads(x[len(dt.PREFIX):]) for x in logs.getvalue().splitlines() if x.startswith(dt.PREFIX)];self.assertEqual(events[-1]['transferred_bytes'],80);self.assertEqual(events[-1]['available_bytes'],100);self.assertEqual(events[-1]['remaining_bytes'],0)
    def test_no_provider_callback_reports_unknown(self):
        import huggingface_hub as hf
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'model.bin';file.write_bytes(b'123')
            def download(**kwargs):return str(file)
            with patch.object(dt,'hf_manifest',return_value=('sha',[('model.bin',3,False)])),patch.object(hf,'hf_hub_download',download),contextlib.redirect_stdout(io.StringIO()) as logs:
                dt.hf_transfer('repo');events=[json.loads(x[len(dt.PREFIX):]) for x in logs.getvalue().splitlines() if x.startswith(dt.PREFIX)];self.assertTrue(all(x['transferred_bytes'] is None for x in events));self.assertEqual(events[-1]['available_bytes'],3)
    def test_ollama_stream_observed_delta_and_completion(self):
        fake=io.BytesIO(b'\n'.join(json.dumps(x).encode() for x in [dict(status='pulling',digest='a',total=100,completed=20),dict(status='pulling',digest='a',total=100,completed=70),dict(status='pulling',digest='a',total=100,completed=100),dict(status='success')])+b'\n')
        opener=Mock();opener.open.return_value=fake
        with patch.object(dt,'qwen_estimate',return_value={'total_bytes':100,'files_total':1}),patch.object(dt.urllib.request,'build_opener',return_value=opener),contextlib.redirect_stdout(io.StringIO()) as logs:
            dt.ollama_transfer('qwen2.5:3b');events=[json.loads(x[len(dt.PREFIX):]) for x in logs.getvalue().splitlines() if x.startswith(dt.PREFIX)];self.assertEqual(events[-1]['transferred_bytes'],80);self.assertEqual(events[-1]['remaining_bytes'],0);self.assertEqual(events[-1]['files_done'],1)
    def test_progress_math(self):
        with patch.object(mm,'_TASK',{'status':'running'}):
            self.assertTrue(mm._transfer_event(dt.PREFIX+json.dumps(dict(total_bytes=100,available_bytes=60,remaining_bytes=40,transferred_bytes=20,elapsed=2))))
            t=mm.task();self.assertEqual(t['percent'],60);self.assertEqual(t['transfer']['speed_bps'],10);self.assertEqual(t['transfer']['eta_seconds'],4)
    def test_pause_preserves_usage_and_next(self):
        key=fl.STEPS[0];state={'status':'working','steps':{k:'missing' for k in fl.STEPS},'next':key,'usage':{}}
        def stop(*a,**kw):
            mm.update(transfer={'transferred_bytes':20,'remaining_bytes':80});raise InterruptedError('paused')
        with patch.object(fl,'_STATE',state),patch.object(fl,'_scan',return_value=list(fl.STEPS)),patch.object(mm,'_TASK',{'status':'running'}),patch.object(mm,'_download',side_effect=stop):
            fl._worker(True,'',key);s=fl.state();self.assertEqual(s['status'],'paused');self.assertEqual(s['next'],key);self.assertEqual(s['usage'][key],20);self.assertEqual(s['last_transfer'][key]['remaining_bytes'],80)

@unittest.skipIf(sync_playwright is None,'Optional browser test')
class SetupLayoutTests(unittest.TestCase):
    def test_zoom_scroll_and_confirmation(self):
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium') or None,args=['--no-sandbox']);page=browser.new_page(viewport={'width':800,'height':500});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            html=(STATIC_DIR/'setup.html').read_text();html=html.replace('<link rel="stylesheet" href="/static/styles.css?v=425">','<style>'+ (STATIC_DIR/'styles.css').read_text()+'</style>')
            for name in ('ui-common','setup'):html=html.replace(f'<script src="/static/{name}.js?v=425"></script>','')
            page.set_content(html);page.evaluate("""()=>{let store={};Object.defineProperty(window,'localStorage',{value:{getItem:k=>store[k]??null,setItem:(k,v)=>store[k]=v}});window.fetch=async path=>({ok:true,json:async()=>path.includes('/logs')?[]:{status:'missing',steps:{'large-v3-turbo':'missing',ollama:'missing','qwen2.5:3b':'missing','community-1':'missing'},next:'large-v3-turbo',plans:{'large-v3-turbo':{remaining_bytes:100}},task:{status:'done'}}});}""")
            page.add_script_tag(content=(STATIC_DIR/'ui-common.js').read_text());page.add_script_tag(content=(STATIC_DIR/'setup.js').read_text());page.wait_for_function("!document.querySelector('#setupInstall').disabled")
            self.assertIn('Large-v3 Turbo',page.locator('#setupInstall').inner_text());page.keyboard.press('Control+=');self.assertEqual(page.evaluate('cfZoom.get()'),110);self.assertEqual(page.evaluate("localStorage.getItem('clipforge-ui-zoom-v1')"),'110');page.keyboard.press('Control+-');self.assertEqual(page.evaluate('cfZoom.get()'),100);page.keyboard.press('Control+=');page.keyboard.press('Control+0');self.assertEqual(page.evaluate('cfZoom.get()'),100)
            for width,height,zoom in [(800,500,100),(640,400,150),(1024,600,125),(400,300,200)]:
                page.set_viewport_size({'width':width,'height':height});page.evaluate('(z)=>cfZoom.change(z)',zoom);page.locator('#setupCheck').scroll_into_view_if_needed();self.assertTrue(page.locator('#setupCheck').is_visible());box=page.locator('#setupCheck').bounding_box();self.assertLessEqual(box['y']+box['height'],height+2);self.assertGreaterEqual(box['y'], -2)
            self.assertEqual(errors,[]);browser.close()
