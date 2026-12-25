# Build librgsafemath with Cargo and stage it at a fixed path.
include("${RGSAFEMATH_TARGET_FILE}")

set(target "${RGSAFEMATH_RECORDED_TARGET}")
set(name "${target}")
if(RGSAFEMATH_HOST_WIN32)
  string(REPLACE "\\" "/" name "${name}")
endif()
string(REGEX REPLACE "^.*/|\\.json$" "" name "${name}")

# Only one crate type: a static library then needs no linker for the target, and link-time
# optimization reaches the C library.
set(output_dir "${RGSAFEMATH_TARGET_DIR}")
set(flags rustc -p rgsafemath-capi --lib --crate-type "${RGSAFEMATH_CRATE_TYPE}"
  --manifest-path "${RGSAFEMATH_MANIFEST}" --target-dir "${RGSAFEMATH_TARGET_DIR}")
if(RGSAFEMATH_PROFILE STREQUAL "release")
  list(APPEND flags --release)
endif()
if(NOT target STREQUAL "")
  list(APPEND flags --target "${target}")
  set(output_dir "${RGSAFEMATH_TARGET_DIR}/${name}")
endif()
if(NOT RGSAFEMATH_LINK_ARG STREQUAL "")
  list(APPEND flags -- -C "link-arg=${RGSAFEMATH_LINK_ARG}")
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

# Copies a file of Cargo under its staged name. An equal file keeps its time, so nothing links again.
file(MAKE_DIRECTORY "${RGSAFEMATH_STAGE}")
function(stage built file)
  set(path "${output_dir}/${RGSAFEMATH_PROFILE}/${built}")
  if(NOT EXISTS "${path}")
    message(FATAL_ERROR "Cargo did not write ${path}.")
  endif()
  file(COPY_FILE "${path}" "${RGSAFEMATH_STAGE}/${file}" ONLY_IF_DIFFERENT)
endfunction()
stage("${RGSAFEMATH_BUILT}" "${RGSAFEMATH_FILE}")
if(NOT RGSAFEMATH_IMPLIB STREQUAL "")
  stage("${RGSAFEMATH_IMPLIB}" "${RGSAFEMATH_IMPLIB}")
elseif(NOT RGSAFEMATH_BUILT STREQUAL RGSAFEMATH_FILE)
  file(CREATE_LINK "${RGSAFEMATH_FILE}" "${RGSAFEMATH_STAGE}/${RGSAFEMATH_BUILT}" SYMBOLIC)
endif()
