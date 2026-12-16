// cc_emulate.h - KURHAH_EMULATE_CC: another GPU generation's host-side choices, run on this card (tests only).
//
// The Kurhah-side twin of Strata's emulate.hpp, for sources that must not include Strata (the ds_* engine and the
// headers it reaches).  KURHAH_EMULATE_CC=75|80|86|89 makes these compute-capability queries answer as that card
// would; Strata's emulate.hpp honours the same variable, so one setting moves both.
#pragma once

#include <cstdlib>

namespace kurhah {

/// the emulated compute capability as 10 * major + minor, or 0 (off)
inline int emulated_cc() {
    static const int cc = [] {
        const char* e = std::getenv("KURHAH_EMULATE_CC");
        const int v = e ? std::atoi(e) : 0;
        return v >= 75 && v < 120 ? v : 0;
    }();
    return cc;
}
inline int cc_major_of(int real_major) { return emulated_cc() ? emulated_cc() / 10 : real_major; }
inline int cc_minor_of(int real_minor) { return emulated_cc() ? emulated_cc() % 10 : real_minor; }

}  // namespace kurhah
