// dsh-memfield v2：纯机械层（零工具）——写=会话钩子全量 put，读=agent/pre-step 自动召回注入 <system-reminder>
// 记忆是基础设施不是模型决策点：模型无感知地"想起"旧事，不教它调工具（1107 定案）
export const name = 'memfield'

const FIELD_URL = 'http://127.0.0.1:18095'
// shortcut: 自动 put 截断 8000 字符, 超长工具结果文本开始污染场记忆时升级为摘要
const AUTO_PUT_MAX = 8000
// 注入预算：每级 k 条 / 单条渲染截断 / 总截断——每轮 user 步注入一次，防上下文污染
const RECALL_K = 5
const RECALL_MAX = 2000

export const inject = ['agents']

async function fieldd(path, body, timeoutMs) {
  const res = await fetch(FIELD_URL + path, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!res.ok) throw new Error(`fieldd ${res.status}: ${await res.text()}`)
  return res.json()
}

function renderRecall(d) {
  const out = []
  for (const lv of ['verbatim', 'gist', 'ambient']) {
    for (const r of d[lv] || []) out.push(`[${lv[0]}${r.id}] ${r.who || '—'}: ${String(r.what ?? '').slice(0, 160)}`)
  }
  return out.join('\n').slice(0, RECALL_MAX)
}

export function apply(ctx) {
  // ── 写：每条真人/助手消息自动 put（fire-and-forget，不阻塞循环）──
  const text = (content) => (content ?? []).filter(b => b.type === 'text').map(b => b.text).join('')
  const autoPut = (who, what, sid) => {
    if (!what) return
    void fieldd('/put', { who, what: what.slice(0, AUTO_PUT_MAX), where: `dsh:${sid}` }, 30000)
      .catch(e => ctx.logger.warn(`memfield auto-put: ${String(e.message ?? e)}`))
  }

  ctx.on('session/event', (session, event) => {
    if (session.header.origin === 'subagent' || (session.header.delegationDepth ?? 0) > 0) return
    if (event.type === 'user/message') {
      if (event.data.source?.kind !== 'user') return  // 只记真人消息，注入上下文不记
      autoPut('user', text(event.data.content), session.id)
    } else if (event.type === 'assistant/message') {
      const msg = event.data.message
      const t = text(msg?.content)
      if (t) autoPut(msg?.source?.model ?? 'assistant', t, session.id)
    }
  })

  // ── 读：本步含真 user 消息时召回相关旧记忆，fold 进 pre-step 批次尾（hooks-codex 同款）──
  ctx.on('agent/pre-step', async ({ messages, signal }, next) => {
    const downstream = await next()
    if (downstream.kind !== 'enter') return downstream
    if (!messages.some(m => m.source.kind === 'user')) return downstream
    const q = messages.filter(m => m.source.kind === 'user').map(m => text(m.content)).join('\n').slice(0, 500)
    if (!q.trim()) return downstream
    let body
    try {
      body = renderRecall(await fieldd('/recall', { what: q, who: '', k: RECALL_K }, 5000))
    } catch (e) {
      ctx.logger.warn(`memfield recall skip: ${String(e.message ?? e)}`)
      return downstream  // fieldd 挂/超时：静默降级，不阻塞对话
    }
    if (!body) return downstream
    const reminder = [
      '<system-reminder>',
      '自动召回的场记忆（memfield），[vN]=高置信 / [gN]=要点 / [aN]=弱联想，仅供参考，不代表用户此刻所说：',
      body.replaceAll('</system-reminder>', '<\\/system-reminder>'),
      '</system-reminder>',
    ].join('\n')
    return {
      ...downstream,
      messages: [...downstream.messages, {
        id: crypto.randomUUID(),
        role: 'user',
        content: [{ type: 'text', text: reminder }],
        source: { kind: 'memfield-recall', form: 'notice', summary: 'memfield 场记忆召回' },
      }],
    }
  })
}
