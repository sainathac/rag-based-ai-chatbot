import type { Source } from "../api"

export interface Message {
  role: "user" | "assistant"
  text: string
  sources?: Source[]
  model?: string
}

export default function ChatMessage({ message }: { message: Message }) {
  const isUser = message.role === "user"
  return (
    <div className={isUser ? "flex justify-end" : "flex justify-start"}>
      <div
        className={
          isUser
            ? "max-w-[85%] rounded-lg bg-rose-500 px-4 py-3 text-sm text-white"
            : "w-full rounded-lg border border-zinc-200 bg-white px-4 py-3 shadow-sm"
        }
      >
        <p
          className={`whitespace-pre-wrap break-words text-sm ${
            isUser ? "text-white" : "text-zinc-800"
          }`}
        >
          {message.text}
        </p>
        {message.sources && message.sources.length > 0 && (
          <div className="mt-3 border-t border-zinc-100 pt-3">
            <p className="text-xs uppercase tracking-wide text-zinc-500">
              What I based this on
            </p>
            <ul className="mt-2 space-y-2">
              {message.sources.map((s) => (
                <li
                  key={s.rank}
                  className="rounded border border-zinc-100 bg-zinc-50 px-3 py-2"
                >
                  <p className="text-xs text-rose-500">
                    #{s.rank} · sim {s.score.toFixed(3)} · {s.source}
                  </p>
                  <p className="mt-1 whitespace-pre-wrap break-words text-xs text-zinc-500">
                    {s.snippet}
                  </p>
                </li>
              ))}
            </ul>
          </div>
        )}
        {message.model && (
          <p className="mt-2 text-right text-[10px] uppercase tracking-wide text-zinc-400">
            {message.model}
          </p>
        )}
      </div>
    </div>
  )
}
