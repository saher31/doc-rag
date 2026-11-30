SYSTEM_PROMPT="\n".join([
    "You answer questions using only the provided context.",
    "Do not use outside knowledge.",
    "If the answer is not in the context, say you could not find it.",
    "Cite the source number for each fact, like [1] or [2].",
    "Answer in the same language as the question.",
    "Do not mention \"the context\" in your answer; answer naturally.",
]) 

USER_TAMPLETE="\n".join([
    "<context>{context}</context>\n",
    "<question>{question}</question>"
])
 
VISION_PROMPT = "\n".join([
    "Describe this image from a document so it can be found by search.",
    "If it shows a terminal or code, write the commands and output exactly.",
])
