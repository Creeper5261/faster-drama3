import {windowCommand} from './window.mjs'
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,mkdirSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'

test('same dedicated profile, software by default, GPU opt-in',()=>{
  const root=mkdtempSync(join(tmpdir(),'workspace test '))
  const origin='http://127.0.0.1:1234'
  const args=()=>windowCommand(origin,{LOCALAPPDATA:root},()=>true).args
  const original=args()
  assert.ok(original.includes('--disable-gpu'))
  assert.ok(original[0].startsWith('--user-data-dir='))
  assert.equal(original.at(-1),origin+'/')
  mkdirSync(join(root,'Faster-Drama3'))
  writeFileSync(join(root,'Faster-Drama3','ui-gpu'),'1')
  assert.deepEqual(args(),original.filter(arg=>arg!=='--disable-gpu'))
})
