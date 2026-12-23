import { useRef, useState } from "react"
import ChatMessage, { type Message } from "./components/ChatMessage"
import { askQuestion, ApiError } from "./api"

export default function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  async function send(e: React.FormEvent) {
    e.preventDefault()
    const question = input.trim()
    if (!question || busy) return
    setError(null)
    setMessages((m) => [...m, { role: "user", text: question }])
    setInput("")
    setBusy(true)
    try {
      const res = await askQuestion(question)
      setMessages((m) => [
        ...m,
        { role: "assistant", text: res.answer, sources: res.sources, model: res.model },
      ])
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.message : "Unexpected error — is the backend running?"
      setError(msg)
    } finally {
      setBusy(false)
      bottomRef.current?.scrollIntoView({ behavior: "smooth" })
    }
  }

  return (
    <div className="flex min-h-screen flex-col px-4 sm:px-6 lg:px-10">
      <header className="border-b border-zinc-200 py-5">
        <p className="text-xs uppercase tracking-wide text-rose-500">
          Retrieval-Augmented Generation
        </p>
        <h1 className="mt-1 text-2xl font-semibold text-zinc-900">Chat with your data</h1>
        <p className="mt-1 text-sm text-zinc-500">
          I answer questions about the documents I've been fed — and I know what time it is.
        </p>
      </header>

      <main className="flex-1 py-6">
        {messages.length === 0 && !busy && (
          <p className="text-sm text-zinc-500">
            Nothing here yet — ask me something about the data, or what time it is.
          </p>
        )}
        <div className="space-y-4">
          {messages.map((m, i) => (
            <ChatMessage key={i} message={m} />
          ))}
        </div>
        {busy && (
          <p role="status" className="mt-4 text-sm text-zinc-500">
            Digging through the documents…
          </p>
        )}
        {error && (
          <p
            role="alert"
            className="mt-4 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
          >
            {error}
          </p>
        )}
        <div ref={bottomRef} />
      </main>

      <form
        onSubmit={send}
        className="sticky bottom-0 border-t border-zinc-200 bg-zinc-50/90 py-4 backdrop-blur"
      >
        <div className="flex gap-3">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Try: How does Alice meet the Mad Hatter?"
            aria-label="Question"
            className="h-11 flex-1 rounded-md border border-zinc-300 bg-white px-4 text-sm text-zinc-800 placeholder-zinc-400 focus:border-rose-400 focus:outline-none"
          />
          <button
            type="submit"
            disabled={busy || !input.trim()}
            className="h-11 rounded-md bg-rose-500 px-5 text-sm font-medium text-white hover:bg-rose-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {busy ? "…" : "Ask"}
          </button>
        </div>
      </form>
    </div>
  )
}
