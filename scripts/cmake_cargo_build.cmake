# Build librgsafemath with Cargo and stage the archive at a fixed path.
include("${RGSAFEMATH_TARGET_FILE}")

set(target "${RGSAFEMATH_RECORDED_TARGET}")
set(name "${target}")
if(RGSAFEMATH_HOST_WIN32)
  string(REPLACE "\\" "/" name "${name}")
endif()
string(REGEX REPLACE "^.*/|\\.json$" "" name "${name}")

set(output_dir "${RGSAFEMATH_TARGET_DIR}")
set(flags build -p rgsafemath-capi --manifest-path "${RGSAFEMATH_MANIFEST}" --target-dir "${RGSAFEMATH_TARGET_DIR}")
if(RGSAFEMATH_PROFILE STREQUAL "release")
  list(APPEND flags --release)
endif()
if(NOT target STREQUAL "")
  list(APPEND flags --target "${target}")
  set(output_dir "${RGSAFEMATH_TARGET_DIR}/${name}")
endif()

unset(ENV{CARGO_BUILD_TARGET})
get_filename_component(manifest_dir "${RGSAFEMATH_MANIFEST}" DIRECTORY)
execute_process(
  COMMAND "${RGSAFEMATH_CARGO}" ${flags}
  WORKING_DIRECTORY "${manifest_dir}"
  RESULT_VARIABLE status
)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "Cargo failed with status ${status}.")
endif()

set(built "${output_dir}/${RGSAFEMATH_PROFILE}/${RGSAFEMATH_LIB_NAME}")
if(NOT EXISTS "${built}")
  message(FATAL_ERROR "Cargo did not write ${built}.")
endif()
get_filename_component(stage_dir "${RGSAFEMATH_STAGED}" DIRECTORY)
file(MAKE_DIRECTORY "${stage_dir}")
file(COPY_FILE "${built}" "${stage_dir}/${RGSAFEMATH_LIB_NAME}")
