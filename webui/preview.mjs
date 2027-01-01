import {openWindow,windowPreference} from './window.mjs'
import {createServer,request} from 'node:http'
import {readFileSync} from 'node:fs'

const port = Number(process.env.PORT || 64395)
const backend = Number(process.env.FD3_PORT || 64294)
const host = '127.0.0.1'
let origin
const types = {html:'text/html',css:'text/css',js:'text/javascript'}
const files = new Map(['index.html','workspace.js','desk.js','book-parser.js','desk.css'].map(name =>
  ['/'+name,readFileSync(new URL('dist/'+name,import.meta.url))]))
const traceUntil = process.env.FD3_UI_TRACE==='1' ? Date.now()+1200000 : 0
const paths = new Set(['/health','/preview/books','/preview/references','/preview/transcribe',
  '/preview/engine','/preview/residency','/v1/audio/speech','/v1/audio/voices','/v1/models','/v1/audio/models'])
const server=createServer((req,res)=>{
  const path=req.url==='/'?'/index.html':req.url
  if(req.headers.host!==host+':'+server.address().port || (req.headers.origin && req.headers.origin!==origin)
    || (req.method==='POST' && req.headers.origin!==origin)
    || !['GET','POST'].includes(req.method) || req.headers['sec-fetch-site']==='cross-site')
    return res.writeHead(403).end()
  if(path==='/window') return windowPreference(req,res)
  if(path==='/index.html' && req.method==='GET' && Date.now()<traceUntil)
    return res.writeHead(200,{'content-type':types.html+'; charset=utf-8','cache-control':'no-store'})
      .end(files.get(path).toString().replace('<head','<head data-trace="on"'))
  if(req.method==='GET' && files.has(path))
    return res.writeHead(200,{'content-type':types[path.split('.').pop()]+'; charset=utf-8','cache-control':'no-store'}).end(files.get(path))
  if(!paths.has(path) && !(path==='/preview/timing' && req.method==='POST' && Date.now()<traceUntil)) return res.writeHead(404).end()
  const headers={}
  for(const name of ['content-type','content-length','accept']) if(req.headers[name]) headers[name]=req.headers[name]
  const trace=path==='/preview/references' && req.headers['x-fd3-import']
  if (typeof trace==='string' && /^[a-f0-9-]{36}$/.test(trace)) {
    headers['x-fd3-import']=trace
    const start=performance.now()
    let error
    req.once('error',err=>{error=err.code})
    res.once('close',()=>console.error(JSON.stringify({
      at:new Date().toISOString(),kind:'import',trace,upstream:error,
      status:res.statusCode,received:req.complete,sent:res.writableFinished,
      ms:Math.round(performance.now()-start)
    })))
    res.once('pipe',stream=>stream.once('error',err=>{error=err.code}))
    res.once('upstreamError',err=>{error=err.code})
  }
  const speech=path==='/v1/audio/speech'
  if(speech) {
    for(const flag of ['x-fd3-warmup','x-fd3-context','x-fd3-complete','x-fd3-progressive','x-fd3-guard'])
      if(req.headers[flag]==='1') headers[flag]='1'
    if (req.headers['x-fd3-guard']==='stop') headers['x-fd3-guard']='stop'
    if (/^[1-9][0-9]{0,7}$/.test(req.headers['x-fd3-seed-step']))
      headers['x-fd3-seed-step']=req.headers['x-fd3-seed-step']
    const start=performance.now()
    const kind=headers['x-fd3-warmup']?'warmup':'generation'
    let responseMs=null
    res.once('pipe',()=>{responseMs=Math.round(performance.now()-start)})
    res.once('close',()=>console.error(JSON.stringify({
      at:new Date().toISOString(),kind,status:res.writableFinished?res.statusCode:'aborted',
      responseMs,totalMs:Math.round(performance.now()-start)
    })))
  }
  if(req.method==='POST') headers.origin='http://'+host+':'+backend
  const upstream=request({host,port:backend,path,method:req.method,headers},stream=>{
    res.writeHead(stream.statusCode,stream.headers)
    stream.pipe(res)
    stream.on('error',()=>res.destroy())
  })
  res.on('close',()=>upstream.destroy())
  upstream.on('error',err=>{
    res.emit('upstreamError',err)
    if (res.headersSent) res.destroy()
    else res.writeHead(502).end()
  })
  req.pipe(upstream)
})
server.listen(port,host,()=>{
  origin='http://'+host+':'+server.address().port
  console.log(origin)
  if (process.argv.includes("--open")) openWindow(origin)
})
