# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], True),
        (["--enable-log-requests"], True),
        (["--no-enable-log-requests"], False),
    ],
)
def test_async_request_logging_default_and_override(args, expected):
    parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    assert parser.parse_args(args).enable_log_requests is expected
