import {existsSync} from 'node:fs'
import {join} from 'node:path'
import {spawn} from 'node:child_process'

export function windowCommand(mode,origin,env=process.env,exists=existsSync) {
  if (!['normal','software'].includes(mode) || !env.LOCALAPPDATA) return
  const edge = [env['ProgramFiles(x86)'],env.ProgramFiles,env.LOCALAPPDATA]
    .filter(Boolean).map(root=>join(root,'Microsoft','Edge','Application','msedge.exe')).find(exists)
  if (!edge) return
  const args = mode==='software' ? [
    '--user-data-dir='+join(env.LOCALAPPDATA,'Faster-Drama3','Edge-Compatibility'),
    '--disable-gpu','--no-first-run','--no-default-browser-check'
  ] : []
  return {edge,args:[...args,'--new-window',origin+(mode==='software'?'/#compat':'/')]}
}

export function openWindow(req,res,origin) {
  if (req.method!=='POST' || req.headers.origin!==origin || req.headers['sec-fetch-site']!=='same-origin')
    return res.writeHead(403).end()
  const cmd=process.platform==='win32' && windowCommand(req.headers['x-workspace-mode'],origin)
  if (!cmd) return res.writeHead(400).end()
  const child=spawn(cmd.edge,cmd.args,{stdio:'ignore',shell:false})
  child.once('error',()=>res.writeHead(500).end())
  child.once('spawn',()=>{child.unref();res.writeHead(202).end()})
}
