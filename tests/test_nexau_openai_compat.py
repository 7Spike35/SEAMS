import json

from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

import evolve


def test_openai_sdk_tool_call_is_normalized_before_nexau_parsing():
    from nexau.archs.main_sub.execution.model_response import ModelToolCall

    tool_call = ChatCompletionMessageFunctionToolCall(
        id="call-1",
        type="function",
        function=Function(
            name="read_file",
            arguments='{"file_path":"workspace/systemprompt.md"}',
        ),
    )

    evolve.install_nexau_openai_tool_call_compat()
    parsed = ModelToolCall.from_openai(tool_call)

    assert parsed.name == "read_file"
    assert parsed.arguments == {"file_path": "workspace/systemprompt.md"}
    assert isinstance(parsed.raw_call, dict)
    json.dumps(parsed.arguments)
