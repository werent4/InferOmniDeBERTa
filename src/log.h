#pragma once
#include "omnideberta.h"

namespace omni {

// a message of the library, printf-style, to the callback of setLogCallback or to stderr; a line ends with '\n'
void logMessage(LogLevel level, const char* format, ...);

void initLog();

} // namespace omni
