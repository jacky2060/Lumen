cmake_minimum_required(VERSION 3.13)
project(runner LANGUAGES CXX)

# Define the application target. To change its name, change BINARY_NAME in the
# top-level CMakeLists.txt, not the value here, or `flutter run` will no longer
# work.
#
# Any new source files that you add to the application should be added here.
add_executable(${BINARY_NAME}
  "main.cc"
  "my_application.cc"
  "${FLUTTER_MANAGED_DIR}/generated_plugin_registrant.cc"
)

# Apply the standard set of build settings. This can be removed for applications
# that need different build settings.
apply_standard_settings(${BINARY_NAME})

# Add preprocessor definitions for the application ID.
add_definitions(-DAPPLICATION_ID="${APPLICATION_ID}")

# Link system libgcc_s BEFORE libflutter_linux_gtk so LuaJIT/mpv (and other system
# libraries) resolve _Unwind_RaiseException to system libgcc_s instead of Flutter's
# bundled unwinder (fixes SIGSEGV in mpv lua/ytdl_hook on Arch Linux).
target_link_libraries(${BINARY_NAME} PRIVATE "-Wl,--no-as-needed" gcc_s "-Wl,--as-needed")
target_link_libraries(${BINARY_NAME} PRIVATE flutter)
target_link_libraries(${BINARY_NAME} PRIVATE PkgConfig::GTK)

target_include_directories(${BINARY_NAME} PRIVATE "${CMAKE_SOURCE_DIR}")
