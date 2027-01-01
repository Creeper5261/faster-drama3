import {existsSync, mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs'
import {randomUUID} from 'node:crypto'
import {join} from 'node:path'
import {spawn} from 'node:child_process'

function readGpu(root) {
  try { return readFileSync(join(root,'ui-gpu'),'utf8')==='1' }
  catch(e) { if(e.code==='ENOENT') return false; throw e }
}

export function windowCommand(origin,env=process.env,exists=existsSync) {
  if (!env.LOCALAPPDATA) return
  const edge = [env['ProgramFiles(x86)'],env.ProgramFiles,env.LOCALAPPDATA]
    .filter(Boolean).map(root=>join(root,'Microsoft','Edge','Application','msedge.exe')).find(exists)
  if (!edge) return
  const root=join(env.LOCALAPPDATA,'Faster-Drama3')
  const args=['--user-data-dir='+join(root,'Edge-Compatibility'),
    '--no-first-run','--no-default-browser-check','--disable-background-mode']
  if (!readGpu(root)) args.push('--disable-gpu')
  return {edge,args:[...args,'--new-window',origin+'/']}
}

export function openWindow(origin) {
  if(process.platform!=='win32') return
  const cmd=windowCommand(origin)
  if(!cmd) return
  const child=spawn(cmd.edge,cmd.args,{stdio:'ignore',detached:true,shell:false})
  child.once('error',()=>console.warn('请手动打开 '+origin))
  child.unref()
}

// Called only after the preview server verifies Host and Origin.
export async function windowPreference(req,res) {
  if(req.method!=='POST' || !process.env.LOCALAPPDATA) return res.writeHead(404).end()
  if(req.headers['content-type']!=='application/json' || !(Number(req.headers['content-length'])<=256))
    return res.writeHead(400).end()
  try {
    let raw=''
    for await(const chunk of req) raw+=chunk
    const data=JSON.parse(raw)
    const valid = (key,value) => {
      switch(key) {
        case 'theme': return value==='light'||value==='dark'
        case 'refSeconds': return typeof value==='number' && value>=1 && value<=8.9
        case 'enabled': case 'autoplay': case 'batchListen': return typeof value==='boolean'
        default: return false
      }
    }
    if(!data || Array.isArray(data) || typeof data!=='object' ||
       Object.keys(data).some(key=>!valid(key,data[key])))
      return res.writeHead(400).end()
    const root=join(process.env.LOCALAPPDATA,'Faster-Drama3')
    if(Object.keys(data).length) mkdirSync(root,{recursive:true})
    for(const [key,value] of Object.entries(data)) {
      const file=join(root,key==='enabled'?'ui-gpu':'ui-'+key)
      const temp=file+'-'+randomUUID()
      writeFileSync(temp,key==='enabled'?String(Number(value)):JSON.stringify(value))
      renameSync(temp,file)
    }
    const result={enabled:readGpu(root)}
    for(const key of ['theme','autoplay','batchListen','refSeconds']) {
      try {
        const value=JSON.parse(readFileSync(join(root,'ui-'+key),'utf8'))
        if(valid(key,value)) result[key]=value
      } catch(e) { if(e.code!=='ENOENT' && !(e instanceof SyntaxError)) throw e }
    }
    res.writeHead(200,{'content-type':'application/json'}).end(JSON.stringify(result))
  } catch(e) { res.writeHead(e instanceof SyntaxError?400:500).end() }
}

if(process.argv[2]==='--open' && process.argv[1]?.endsWith('window.mjs'))
  openWindow('http://127.0.0.1:'+Number(process.env.PORT || 64395))
