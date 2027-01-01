import {windowCommand} from './window.mjs'
import {test} from 'node:test'
import assert from 'node:assert/strict'
test('isolate software rendering and leave the normal Edge profile unchanged',()=>{
  const origin='http://127.0.0.1:1234'
  const make=mode=>windowCommand(mode,origin,{LOCALAPPDATA:'Local App Data'},()=>true)
  assert.deepEqual(make('normal').args,['--new-window',origin+'/'])
  const args=make('software').args
  assert.ok(args.includes('--disable-gpu'))
  assert.ok(args[0].startsWith('--user-data-dir='))
  assert.equal(args.at(-1),origin+'/#compat')
  assert.equal(make('--arbitrary'),undefined)
})
