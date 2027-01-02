import {mount} from 'svelte'
import References from './References.svelte'
import type {Controls} from './types'

const list = document.getElementById('clip-list')!
Object.assign(list, {
  mountRows(target: HTMLElement, controls: Controls) {
    return mount(References, {target,props:{list, controls}})
  }
})
// Install the renderer before starting the shared editor, queue and book controllers.
import('../python/faster_drama3/web/desk.js')
