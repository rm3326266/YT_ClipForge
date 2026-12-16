"""Browser verification of new project and module-management controls (mocked backend)."""
from pathlib import Path
import re
import shutil
import pytest

playwright=pytest.importorskip('playwright.sync_api')
STATIC=Path(__file__).resolve().parents[1]/'app'/'static'

def test_new_workspace_actions():
    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium') or None,args=['--no-sandbox'])
        page=browser.new_page();page.set_default_timeout(7000);errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('dialog',lambda dialog:dialog.accept())
        html=re.sub(r'<script src="/static/[^\"]+"></script>','',(STATIC/'index.html').read_text())
        html=re.sub(r'<link rel="stylesheet" href="/static/[^\"]+"\s*/>','',html)
        page.set_content(html);page.add_style_tag(content=(STATIC/'styles.css').read_text())
        page.evaluate('''()=>{
          window.job={job_id:'abcd1234',pipeline:'ai_first',title:'Cached video',channel:'Test',duration:20,status:'ready',progress:100,message:'Ready',authorized:true,video_path:'local.mp4',full_transcript_ready:true,clips:[],topics:[],warnings:[]};
          window.projects=[{job_id:'abcd1234',name:'Cached video',title:'Cached video',status:'ready',progress:100,duration:20,clip_count:0,accepted_count:0,exported_count:0,source_available:true}];
          window.calls=[];window.depTask={status:'idle',stage:'Ready',percent:0};
          window.fetch=async(path,opts={})=>{
            let data={}; const method=opts.method||'GET';window.calls.push({path,method,body:opts.body?JSON.parse(opts.body):null});
            if(path==='/api/system') data={encoders:{libx264:{ok:true,speed:4}},presets:[],content_profiles:{},semantic_model:'qwen3.5:4b'};
            else if(path==='/api/jobs')data=window.projects.length?[window.job]:[];
            else if(path==='/api/projects')data=window.projects;
            else if(path==='/api/library')data=[];
            else if(path==='/api/projects/abcd1234'&&method==='DELETE'){window.projects=[];data={deleted:true};}
            else if(path.endsWith('/fresh-analysis')){data={...window.job,job_id:'abcd1235'};}
            else if(path.startsWith('/api/jobs/'))data=window.job;
            else if(path==='/api/developer/dependencies'&&method==='POST'){window.depTask={status:'running',stage:'Repairing yt-dlp',action:'dependency_repair',model:'yt-dlp'};data=window.depTask;}
            else if(path==='/api/developer/dependencies')data={restart_required:false,hints:{'yt-dlp':'Downloader error detected'},packages:[{name:'yt-dlp',version:'2025.1.1',requirement:'>=2025.1.1',compatible:true,repairable:true}]};
            else if(path==='/api/developer/status')data={task:window.depTask,loaded:[]};
            else if(path.includes('/logs'))data=[];
            else if(path==='/api/developer/models')data=[];
            return {ok:true,json:async()=>JSON.parse(JSON.stringify(data))};
          };
        }''')
        page.add_script_tag(content=(STATIC/'app.js').read_text())
        page.add_script_tag(content=(STATIC/'developer.js').read_text())
        page.evaluate('renderJob(window.job)')
        assert page.locator('#freshAnalysisBtn').is_enabled() and page.locator('#retryAiBtn').is_enabled()
        page.locator('#freshAnalysisBtn').click()
        page.wait_for_function("window.calls.some(c=>c.path.endsWith('/fresh-analysis')&&c.body.fresh_transcription===true)")
        # Restore the initial project after the mocked fresh action; close any poll.
        page.evaluate('if(state.pollTimer)clearInterval(state.pollTimer);state.pollTimer=null;renderJob(window.job)')
        page.locator('#projectHub summary').click();page.get_by_role('button',name='Delete project').click()
        page.wait_for_function("window.calls.some(c=>c.path==='/api/projects/abcd1234'&&c.method==='DELETE')")
        page.wait_for_function('state.currentJob===null&&!state.starting')
        page.locator('#developerTab').click();page.get_by_text('Downloader error detected',exact=True).first.wait_for()
        page.get_by_role('button',name='Update / reinstall').click()
        page.wait_for_function("window.calls.some(c=>c.path==='/api/developer/dependencies'&&c.method==='POST'&&c.body.confirmed&&c.body.package==='yt-dlp')")
        assert errors==[]
        browser.close()
