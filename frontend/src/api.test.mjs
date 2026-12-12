import { test } from 'node:test'
import assert from 'node:assert/strict'
import { api, request } from './api.ts'

test('API error includes server message', async () => {
  const previous = globalThis.fetch
  globalThis.fetch = async () => new Response(JSON.stringify({error:{message:'Model unavailable'}}), {status:409})
  try { await assert.rejects(request('/api/v1/analyses'), /Model unavailable/) }
  finally { globalThis.fetch = previous }
})

test('empty successful response is accepted', async () => {
  const previous = globalThis.fetch
  globalThis.fetch = async () => new Response(null, {status:204})
  try { assert.equal(await request('/api/v1/videos/id', {method:'DELETE'}), undefined) }
  finally { globalThis.fetch = previous }
})

test('library search and paging reach the backend with encoded parameters', async () => {
  const previous = globalThis.fetch
  let requested
  globalThis.fetch = async (url) => { requested = new URL(url, 'http://localhost'); return new Response(JSON.stringify({items:[],total:0}), {status:200}) }
  try {
    await api.videos(20, 'camera & entrance')
    assert.equal(requested.searchParams.get('offset'), '20')
    assert.equal(requested.searchParams.get('search'), 'camera & entrance')
    await api.incidents(40, 'CONFIRMED', 'job-id')
    assert.equal(requested.searchParams.get('review_status'), 'CONFIRMED')
    assert.equal(requested.searchParams.get('job_id'), 'job-id')
  } finally { globalThis.fetch = previous }
})
