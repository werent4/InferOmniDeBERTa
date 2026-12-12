#pragma once

#include <string>
#include <vector>

struct cJSON;

namespace omni {

class JsonParser
{
public:
    static std::string getString(cJSON* obj, const char* key) ;

    static std::string getStringOptional(cJSON* obj, const char* key, std::string optional="");
  
    static bool getBool(cJSON* obj, const char* key) ;

    static bool getBoolOptional(cJSON* obj, const char* key, bool optional=false);

    static int getInt(cJSON* obj, const char* key);

    static int getIntOptional(cJSON* obj, const char* key, int optional, int def=0);

    static float getFloat(cJSON* obj, const char* key);

    static double getDouble(cJSON* obj, const char* key);

    static std::vector<float> getFloatArray(cJSON* obj, const char* key);

    static std::vector<int> getIntArray(cJSON* obj, const char* key);

    static cJSON* getObject(cJSON* obj, const char* key);

    static std::vector<std::string> getStringArray(cJSON* obj, const char* key);

    static std::vector<std::string> getStringArrayOptional(cJSON* obj, const char* key, std::vector<std::string> optional = {});
};

} // namespace omni
