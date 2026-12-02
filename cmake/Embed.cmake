# SPDX-License-Identifier: MIT
file(READ "${INPUT}" data HEX)
string(LENGTH "${data}" length)
math(EXPR remainder "${length} % 8")
if(NOT remainder EQUAL 0 OR length EQUAL 0)
  message(FATAL_ERROR "Invalid SPIR-V size")
endif()
string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])" "0x\\4\\3\\2\\1u," words "${data}")
file(WRITE "${OUTPUT}" "// SPDX-License-Identifier: MIT\n#pragma once\n#include <cstdint>\nnamespace cynac::shaders { inline constexpr uint32_t ${SYMBOL}[] = {${words}}; }\n")
