import { useState } from 'react'

const CATEGORIES = [
  { title: 'Fixed Deposits', sub: 'Interest rates and maturity', q: 'What is the minimum fixed deposit amount?' },
  { title: 'Payments & UPI', sub: 'Refunds and limits', q: 'When will a failed UPI transaction be reversed?' },
  { title: 'Credit Cards', sub: 'Fees and rewards', q: 'What are the credit card annual fees and cashback benefits?' },
  { title: 'Personal Loans', sub: 'EMI and foreclosure', q: 'What are the personal loan foreclosure charges?' },
  { title: 'KYC & Security', sub: 'Verification and fraud', q: 'What documents are accepted for KYC?' },
  { title: 'Savings Accounts', sub: 'Interest and charges', q: 'When is savings account interest credited?' },
]

export default function App() {
  const [messages, setMessages] = useState([
    { role: 'bot', text: 'Hello! Ask me anything about FinBase financial products and services.', sources: [] },
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)

  async function ask(question) {
    const q = question.trim()
    if (!q || loading) return
    setMessages((m) => [...m, { role: 'user', text: q, sources: [] }])
    setInput('')
    setLoading(true)
    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, conversation_id: 'web' }),
      })
      const data = await res.json()
      setMessages((m) => [...m, { role: 'bot', text: data.answer, sources: data.sources || [] }])
    } catch {
      setMessages((m) => [...m, { role: 'bot', text: 'Something went wrong. Is the backend running on port 8000?', sources: [] }])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <header>
        <h1>FinBase Support</h1>
        <p>AI-powered financial assistance · answers from the FinBase knowledge base with sources</p>
      </header>
      <main>
        <div className="cards">
          {CATEGORIES.map((c) => (
            <div className="card" key={c.title} onClick={() => ask(c.q)}>
              <b>{c.title}</b>
              <span>{c.sub}</span>
            </div>
          ))}
        </div>

        <div className="chat">
          {messages.map((m, i) => (
            <div className={`msg ${m.role}`} key={i}>
              {m.text}
              {m.sources.length > 0 && (
                <div className="sources">
                  Sources:{' '}
                  {m.sources.map((s) => `${s.document} (${s.category}, page ${s.page})`).join(' | ')}
                </div>
              )}
            </div>
          ))}
          {loading && <div className="msg bot">Searching knowledge base...</div>}
        </div>

        <div className="row">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && ask(input)}
            placeholder="Ask your question..."
          />
          <button onClick={() => ask(input)}>Send</button>
        </div>
        <button className="clear" onClick={() => setMessages(messages.slice(0, 1))}>
          Clear chat
        </button>
      </main>
    </div>
  )
}
